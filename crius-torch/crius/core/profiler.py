#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Author: Chunyu Xue

""" Main entrypoint of Crius Torch-like profiler. 

This module is independent to the underlying training backend (e.g., Megatron).
"""

from typing import (Any, Tuple, Optional, List, Callable, Dict)
import numpy as np
import pickle

import torch
from torch import nn

from crius.core.utils import estimate_model_memory_access_gb
from crius.model_parallel.utils import ParallelismPlan
from crius.compile import (compile, CompileConfigs)
from crius.compile.graph import IRGraph, IRNode
# from crius.offline.offline_profiler import CriusOfflineDataManager
from crius.offline.offline_recorder import OfflineDataRecorder
from crius.offline.offline_profiler import CriusOfflineDataManager
from crius.global_envs import logger, global_configs, dtype_to_bytes


class CriusDistProfiler:
    """ Crius Torch-like disaggregated profiler. 
    
    Roadmap of this module: (1) Operator disaggregation, and (2) Device-free model profiling.
    """

    def __init__(self, profiled_data_path: Optional[str] = None) -> None:
        self._profiled_data = self._load_profiled_data(profiled_data_path)

    def _load_profiled_data(self, profiled_data_path: Optional[str] = None) -> None:
        """ Load profiled data from the given path. 
        
        This function is used to load offline profiled data of operator latencies.
        """
        if profiled_data_path is None:
            logger.warning(f"No profiled data path provided, using latencies of all 1.0ms for debug.\n\n")
            return None
        
        with open(profiled_data_path, 'rb') as f:
            profiled_data = pickle.load(f)
        return profiled_data

    def profile(
        self, model: nn.Module, 
        parallelism_plan: ParallelismPlan,
        only_forward: bool = False,
        base_input_args: Tuple[Any] = None,
        base_input_kwargs: Dict[str, Any] = None,
        graph: IRGraph = None,
        bw_graph: IRGraph = None,
        partition_pipeline_stages_func: Callable = None,
        check_oom: bool = True,
    ) -> Optional[float]:
        """ Profile the model. 
        
        Args:
            model: Torch-like model to be profiled.
            parallelism_plan: Parallelism plan of the model.
            only_forward: If True, only profile the forward pass. Default is False.
            base_input_args: (Optional) Input arguments of model `.forward()` for IR graph transformation.
            base_input_kwargs: (Optional) Input keyword arguments of model `.forward()` for IR graph transformation.
            graph: (Optional) Pre-generated forward IR graph.
            bw_graph: (Optional) Pre-generated backward IR graph.
            check_oom: (Optional): If true, check out-of-memory after stage partition.
        
        Returns:
            e2e_latency: End-to-end pipeline latency of the model in milliseconds, or None
        """
        
        params_dtype = getattr(getattr(model, "config", {}), "params_dtype", torch.float16)
        # Step 0. (Optional) Compile the model into IR graph
        if graph is None:
            assert base_input_args is not None and base_input_kwargs is not None, \
                f"When no pre-generated IR graphs, must provide base inputs for compilation in profiler."
            compile_configs = CompileConfigs(
                base_input_args=base_input_args,
                base_input_kwargs=base_input_kwargs,
                parallelism_plan=parallelism_plan,
            )
            graph, bw_graph = compile(model, compile_configs)
        
        if partition_pipeline_stages_func is not None:
            partition_pipeline_stages_func(graph, parallelism_plan, bw_graph)

        # Step 0. (Optional) Check OOM
        if check_oom:
            (max_stage_weight_mem, max_stage_act_mem, 
            max_stage_optim_mem, max_stage_grad_mem) = estimate_model_memory_access_gb(parallelism_plan, graph, bw_graph)
            if np.sum(
                max_stage_weight_mem + max_stage_act_mem + max_stage_optim_mem + max_stage_grad_mem
            ) > global_configs.per_device_memory_capacity_in_gb:
                return -1.0    # OOM occurs

        # Step 1. Query and record per-operator latencies
        graph, bw_graph = self._query_operator_latencies_ms(graph, parallelism_plan, bw_graph)
        logger.debug("\n\n============> Forward graph")
        for node in graph.nodes:
            prefix_str_, suffix_str_ = "", ""
            if node.layer_type in (
                "gemm", "bmm", "baddbmm", "layernorm", "dropout", "masked_fill_", "softmax",
                "all_reduce", "all_gather", "all_to_all", "reduce_scatter", 
            ):
                prefix_str_ = "\033[1;37;42m------> [HEAVY-OP] "
                suffix_str_ = "\033[0m"
            latency = getattr(node, "latency", None)
            logger.debug(f"{prefix_str_}Node target: {node.target} | " + 
                         f"OP type: {node.op} | Layer type: {node.layer_type} | Stage index: {node.stage_index} |" + 
                         f"Input shapes: {node.input_shapes} | Output shapes: {node.output_shapes} | " + 
                         f"Latency: {latency} | Layout: {node.layout}{suffix_str_}\n")
        if bw_graph is not None:
            logger.debug("\n\n============> Backward graph")
            prefix_str_, suffix_str_ = "", ""
            for node in bw_graph.nodes:
                latency = getattr(node, "latency", None)
                logger.debug(f"{prefix_str_}Node target: {node.target} | " + 
                             f"OP type: {node.op} | Layer type: {node.layer_type} | Stage index: {node.stage_index} |" + 
                             f"Input shapes: {node.input_shapes} | Output shapes: {node.output_shapes} | " + 
                             f"Latency: {latency} | Layout: {node.layout}{suffix_str_}\n")

        # Step 2. Compute per-stage latency
        stage_latencies, grad_sync_latencies = self._compute_stage_latencies(graph, parallelism_plan, bw_graph)  
        p2p_latencies = self._estimate_p2p_latencies_in_pp(graph, parallelism_plan, params_dtype)
        if not global_configs.enable_backward_graph_generation and parallelism_plan.data_parallel_degree > 1:
            # Estimate grad sync latencies in DP backward pass
            grad_sync_latencies = self._estimate_grad_sync_latencies_in_dp_backward(
                graph, parallelism_plan, params_dtype,
            )
        logger.info(f"=========> Per-stage latencies (ms): {stage_latencies}")
        logger.info(f"=========> Per-stage grad sync latencies (ms): {grad_sync_latencies}")
        logger.info(f"=========> Per-stage P2P latencies (ms): {p2p_latencies}")
        
        # Step 3. Model end-to-end pipeline latency
        e2e_latency = self._model_e2e_pipeline_latency_with_oom_check(
            stage_latencies, grad_sync_latencies, p2p_latencies, parallelism_plan, only_forward,
        )
        return e2e_latency

    def _query_operator_latencies_ms(self, graph: IRGraph, parallelism_plan: ParallelismPlan, bw_graph: IRGraph = None):
        """ Query operator latencies(ms) from offline profiled data. """

        def __query_one_graph(graph_): 
            for node in graph_.nodes:
                if (
                    str(node.op) in ("call_module", "call_function", "call_method") and
                    "unknown" not in node.layer_type
                ):
                    node_latency = 0.0
                    if self._profiled_data is not None:
                        # Query the latency from the profiled data
                        input_shapes, output_shapes = node.input_shapes, node.output_shapes
                        batch_size, seq_len, left_op_hidden_dim, right_op_hidden_dim, layout = None, None, None, None, None
                        comm_group_size, num_comm_nodes, comm_data_size = None, None, None
                        assert parallelism_plan.num_attn_heads % parallelism_plan.tensor_parallel_degree == 0, \
                            f"The number of attention heads should be divisible by TP size."
                        num_attn_heads_per_rank = parallelism_plan.num_attn_heads // parallelism_plan.tensor_parallel_degree

                        if node.layer_type in ("all_reduce", "all_gather", "all_to_all", "reduce_scatter", ):
                            if node.node_parallelism is None:
                                continue    # This node is a not-used placeholder (not defined in comm op insertion 
                                            # rules) in model forward definition.

                            comm_group_size, num_comm_nodes = self._get_comm_group_size_and_count(node, parallelism_plan)
                            comm_data_size = np.prod(list(input_shapes))
                        
                        elif node.layer_type in ("gemm", "bmm", "baddbmm", "layernorm", "dropout", "masked_fill_", "softmax"):
                            assert getattr(node, "layout", None) is not None
                            layout = [l.split(":") for l in node.layout.split(",")]
                            batch_size_indices = self._get_one_dim_index("b", layout)
                            seq_len_indices = self._get_one_dim_index("s", layout)
                            left_op_hidden_dim_indices = self._get_one_dim_index("h1", layout)
                            right_op_hidden_dim_indices = self._get_one_dim_index("h2", layout)

                            if "*" not in node.layout:
                                batch_size = input_shapes[batch_size_indices[0]][batch_size_indices[1]] \
                                    if batch_size_indices is not None else None
                                seq_len = input_shapes[seq_len_indices[0]][seq_len_indices[1]] \
                                    if seq_len_indices is not None else None
                                left_op_hidden_dim = input_shapes[left_op_hidden_dim_indices[0]][left_op_hidden_dim_indices[1]] \
                                    if left_op_hidden_dim_indices is not None else None
                                right_op_hidden_dim = input_shapes[right_op_hidden_dim_indices[0]][right_op_hidden_dim_indices[1]] \
                                    if right_op_hidden_dim_indices is not None else None
                            else:
                                # Hardcoded when has merged dimensions (e.g., "h1:s*b,s*b:h2")
                                if node.layout == "h1:s*b,s*b:h2":
                                    assert len(input_shapes[0]) == len(input_shapes[1]) == 2
                                    batch_size = 1
                                    seq_len = input_shapes[0][1]    # Accumulated
                                    left_op_hidden_dim = input_shapes[0][0]
                                    right_op_hidden_dim = input_shapes[1][1]
                                else:
                                    raise ValueError(f"Unsupported hardcoded node layout: {node.layout}")

                            if node.layer_type == "dropout":
                                if node.layout == "s:b:h1":
                                    num_attn_heads_per_rank = None
                                elif node.layout == "b:n:s:s":
                                    left_op_hidden_dim = None

                        else:
                            logger.warning(f"Ignored node type {node.layer_type} in latency query.")

                        query_key = OfflineDataRecorder.get_query_key(
                            node.layer_type, batch_size, seq_len, left_op_hidden_dim, right_op_hidden_dim, 
                            node.layout, num_attn_heads_per_rank, num_comm_nodes, comm_group_size, 
                            comm_data_size, attn_head_split=False,
                        )

                        if query_key in self._profiled_data:
                            node_latency = self._profiled_data[query_key]["latency_ms"]
                        elif query_key is not None:
                            if node.layer_type in ("all_reduce", "all_gather", "all_to_all", "reduce_scatter", ):
                                # Estimate communication operator latency with interpolation
                                node_latency = CriusOfflineDataManager.estimate_communication_latency_ms(
                                    node.layer_type, comm_data_size, comm_group_size, num_comm_nodes, self._profiled_data,
                                )
                            else:
                                raise ValueError(f"Query key {query_key} not found in profiled data.")
                                logger.warning(f"Query key {query_key} not found in profiled data, using default latency {node_latency}ms.")

                        if (
                            node.layer_type == "all_reduce" and getattr(node, "node_parallelism", "") == "tp" and 
                            parallelism_plan.pipeline_per_stage_forced_tp_all_reduce_overhead_ms is not None and
                            parallelism_plan.pipeline_per_stage_forced_tp_all_reduce_overhead_ms[node.stage_index] > 0.0
                        ):
                            # Forcibly overwrite TP all-reduce overhead. This is a workaround when each 
                            # stage shares heterogeneous bandwidth.
                            node_latency = parallelism_plan.pipeline_per_stage_forced_tp_all_reduce_overhead_ms[node.stage_index]
                    
                    setattr(node, "latency", node_latency)
                else:
                    # Non dominant nodes
                    setattr(node, "latency", None)
        
        __query_one_graph(graph)
        if bw_graph is not None:
            __query_one_graph(bw_graph)

        checkout_node_latencies = False     # For debug
        if checkout_node_latencies:
            accumulated_latency = 0.0
            for node in graph.nodes:
                if node.layer_type in (
                    "gemm", "bmm", "baddbmm", "layernorm", "dropout", "masked_fill_", "softmax", "all_reduce",
                ):
                    accumulated_latency += node.latency
                    logger.info(node.layer_type, node.input_shapes, node.layout, node.latency, accumulated_latency)

            logger.info("\n\n\n\n\n")
            
            accumulated_latency = 0.0
            for node in bw_graph.nodes:
                if node.layer_type in ("gemm", "bmm", "baddbmm", "all_reduce"):
                    accumulated_latency += node.latency
                    logger.info(node.layer_type, node.input_shapes, node.layout, node.latency, accumulated_latency)
            exit(0)

        return graph, bw_graph
    
    def _get_one_dim_index(self, dim_str: str, layout: List[List[str]]) -> Tuple[int]:
        """ Get the first 2D indices from the layout. 
        
        Example: (input) 'b' -> [['b', 's', 'h1'], ['h1', 'h2']] -> (return) [0, 0]
        """
        for i, sub_layout in enumerate(layout):
            for j, dim in enumerate(sub_layout):
                if dim == dim_str:
                    return (i, j)
        return None
    
    def _get_comm_group_size_and_count(
        self, node: IRNode, parallelism_plan: ParallelismPlan, forced_parallelism: str = None,
        stage_index: int = None,
    ) -> Tuple[int, int]:
        """ Get the communication group size and number of GPU nodes. """

        # In Megatron, the rank mapping is [TP] -> [DP] -> [PP].
        # For example, assume ther are 2 nodes (node 0: rank 0-7, node 1: rank 8-15).
        # If he TP-DP-PP parallelism is 4-2-2, then the rank mapping is:
        # - TP groups x 4: [0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]
        # - DP groups x 8: [0, 4], [1, 5], [2, 6], [3, 7], [8, 12], [9, 13], [10, 14], [11, 15]
        # - PP groups x 8: [0, 8], [1, 9], [2, 10], [3, 11], [4, 12], [5, 13], [6, 14], [7, 15] 
        # See: https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py#L272
        
        tp = parallelism_plan.tensor_parallel_degree
        dp = parallelism_plan.data_parallel_degree
        pp = parallelism_plan.pipeline_parallel_degree
        parallelism = node.node_parallelism if forced_parallelism is None else forced_parallelism
        if parallelism == "tp":
            num_comm_nodes = int(np.ceil(tp / global_configs.num_devices_per_node))
            return (tp, num_comm_nodes)
        elif parallelism == "dp":
            if parallelism_plan.use_many_to_many_all_reduce_dp_bw_offline_data:
                # Those TP ranks that share the same part of model parameters constitute the same DP group, 
                # in which the gradient synchronization is performed.
                group_size = dp
                num_pp_groups_per_node = max(1, pp // global_configs.num_nodes)
                num_comm_nodes = dp // \
                    max(1, global_configs.num_devices_per_node // (tp * num_pp_groups_per_node))
                return (group_size, num_comm_nodes)
            
            else:
                # Perform gradient synchronization across all GPUs
                logger.warning(f"This method should be deprecated and only reserved in case that you have no " + 
                               f"many-to-many all-reduce offline data.")
                group_size = global_configs.num_devices_per_node * global_configs.num_nodes
                num_comm_nodes = global_configs.num_nodes
                return (group_size, num_comm_nodes)

        elif parallelism == "pp":
            # Pipeline parallelism is the outermost parallelism
            assert pp > 1
            use_many_to_many_p2p = parallelism_plan.use_many_to_many_p2p_offline_data
            if global_configs.num_nodes == 1:
                # Homogeneous intra-node P2P bandwidth
                return (2 * (dp * tp), 1) if use_many_to_many_p2p else (2, 1)

            elif pp <= global_configs.num_nodes:
                # Homogeneous inter-node P2P bandwidth
                return (2 * (dp * tp), 2 * (dp * tp) // global_configs.num_devices_per_node) if use_many_to_many_p2p else (2, 2)
            
            else:
                # Heterogeneous intra/inter-node P2P bandwidth
                # Determine whether this stage introduces inter-node or intra-node P2P communication
                assert pp % global_configs.num_nodes == 0, \
                    f"Pipeline degree ({pp}) must be divisible by the number of nodes ({global_configs.num_nodes})."
                num_pp_groups_per_node = pp // global_configs.num_nodes
                if (stage_index + 1) % num_pp_groups_per_node != 0:
                    # Intra-node P2P bandwidth
                    return (2 * (global_configs.num_devices_per_node // num_pp_groups_per_node), 1) if use_many_to_many_p2p else (2, 1)
                else:
                    # Inter-node P2P bandwidth
                    return (2 * (global_configs.num_devices_per_node // num_pp_groups_per_node), 2) if use_many_to_many_p2p else (2, 2)
        else:
            raise NotImplementedError("Unsupported node parallelism plan...")

    def _compute_stage_latencies(
        self, graph: IRGraph, parallelism_plan: ParallelismPlan, bw_graph: Optional[IRGraph],
    ) -> Tuple[List[List[float]], List[float]]:
        """ Compute per-stage latencies. """

        stage_latencies = [[0.0, 0.0] for _ in range(parallelism_plan.pipeline_parallel_degree)]
        grad_sync_latencies = [0.0 for _ in range(parallelism_plan.pipeline_parallel_degree)]
        for i, node in enumerate(list(graph.nodes)):
            # Accumulate latency
            assert node.stage_index is not None, "Forward node stage index is not set."
            if node.latency is not None and node.stage_index is not None:
                stage_latencies[node.stage_index][0] += node.latency
        
        if global_configs.only_forward:
            return stage_latencies
        
        if not global_configs.enable_backward_graph_generation:
            # For backward pass, we assume the latency is 2x of the forward pass.
            logger.warning("No backward graph generation, use '2x forward stage latency' to estimate backward stage latency.")
            for i in range(parallelism_plan.pipeline_parallel_degree):
                stage_latencies[i][1] = stage_latencies[i][0] * 2.0

            # Special cases
            if parallelism_plan.tensor_parallel_degree > 1:
                # Remove additional all-reduce latencies in backward pass, because each all-reduce in forward
                # only corresponds to a single all-reduce in backward, not two.
                for node in graph.nodes:
                    if node.node_parallelism == "tp" and node.layer_type == "all_reduce":
                        stage_latencies[node.stage_index][1] -= node.latency

        else:
            assert bw_graph is not None
            for node in bw_graph.nodes:
                assert node.stage_index is not None, "Backward node stage index is not set."
                if node.latency is None or node.stage_index is None:
                    continue

                if (node.node_pass == "backward" and node.node_parallelism == "dp" and node.layer_type == "all_reduce"):
                    # The gradient sync of DP is conduncted at last per-batch instead of per-microbatch. We should seperate this
                    # rather than accounting it in the latency of backward stages.
                    grad_sync_latencies[node.stage_index] += node.latency
                else:
                    # Normal backward nodes
                    stage_latencies[node.stage_index][1] += node.latency

        return stage_latencies, grad_sync_latencies

    def _estimate_grad_sync_latencies_in_dp_backward(
        self, graph: IRGraph, parallelism_plan: ParallelismPlan, params_dtype: torch.dtype,
    ) -> List[float]:
        """ Estimate gradient synchronization latencies in data-parallel backward pass, used when 
        `global_configs.enable_backward_graph_generation` is disabled.
        
        Args:
            graph: Forward IR graph.
            parallelism_plan: The parallelism plan for the model to be profiled with.
            params_dtype: Data type of model parameters.
        """

        if (
            parallelism_plan is None or
            parallelism_plan.data_parallel_degree == 1 or
            graph is None
        ):
            return []    # No gradient synchronization needed

        # FIXME(chunyu): Seems that the grad sync communication size is not totally matched with the ground truth.
        comm_group_size, num_comm_nodes = self._get_comm_group_size_and_count(None, parallelism_plan, "dp")
        # nbytes_per_numel = dtype_to_bytes[params_dtype]
        grad_sync_comm_sizes = [0 for _ in range(parallelism_plan.pipeline_parallel_degree)]
        grad_sync_latencies = [0.0 for _ in range(parallelism_plan.pipeline_parallel_degree)]
        for node in graph.nodes:
            if node.layer_type == "gemm":
                # Estimate the weight gradient size of this gemm node
                assert len(node.input_shapes) == 2, "Invalid gemm input shapes."
                assert len(node.input_shapes[1]) == 2, f"Invalid gemm weight shape: {node.input_shapes[1]}."
                weight_numel = np.prod(node.input_shapes[1])
                # comm_data_size = weight_numel * nbytes_per_numel
                comm_data_size = weight_numel
                grad_sync_comm_sizes[node.stage_index] += int(comm_data_size)

        for i in range(parallelism_plan.pipeline_parallel_degree):
            comm_data_size = grad_sync_comm_sizes[i]
            query_key = OfflineDataRecorder.get_query_key(
                "all_reduce", None, None, None, None, None, None, num_comm_nodes, comm_group_size, comm_data_size,
            )
            grad_sync_latency = 0.0
            if self._profiled_data is not None and query_key in self._profiled_data:
                grad_sync_latency = self._profiled_data[query_key]["latency_ms"]
            else:
                # Estimate communication operator latency with interpolation
                grad_sync_latency = CriusOfflineDataManager.estimate_communication_latency_ms(
                    "all_reduce", comm_data_size, comm_group_size, num_comm_nodes, self._profiled_data,
                )
                # raise ValueError(f"Grad sync query key {query_key} not found " + 
                #                     f"in profiled data for grad sync estimation.")
                # logger.warning(f"Query key {query_key} not found in profiled data for grad sync estimation, " + 
                #                 f"using default latency {node_grad_sync_latency}ms.")
            
            if parallelism_plan.use_many_to_many_all_reduce_dp_bw_offline_data:
                # Each DP group performs a gradient synchronization individually
                grad_sync_latencies[i] = grad_sync_latency * parallelism_plan.tensor_parallel_degree
            else:
                grad_sync_latencies[i] = grad_sync_latency * parallelism_plan.forced_grad_sync_latency_scale_factor

        return grad_sync_latencies

    def _estimate_p2p_latencies_in_pp(
        self, graph: IRGraph, parallelism_plan: ParallelismPlan, params_dtype: torch.dtype,
    ) -> List[List[float]]:
        """ Estimate P2P communication latencies in pipeline-parallel forward/backward pass. """

        if (
            parallelism_plan is None or
            parallelism_plan.pipeline_parallel_degree == 1 or
            graph is None
        ):
            return []    # No P2P communication needed
        
        if parallelism_plan.pipeline_forced_p2p_overhead_ms > 0:
            return [
                parallelism_plan.pipeline_forced_p2p_overhead_ms 
                    for _ in range(parallelism_plan.pipeline_parallel_degree - 1)
            ]

        # nbytes_per_numel = dtype_to_bytes[params_dtype]
        p2p_latencies = [[0.0, 0.0, 0.0] for _ in range(parallelism_plan.pipeline_parallel_degree - 1)]
        cur_stage_index = 0
        for node in graph.nodes:
            if node.stage_index != cur_stage_index:
                assert node.stage_index == cur_stage_index + 1, "Invalid stage index increment."        
                assert len(node.input_shapes) == 1, f"Invalid P2P node input shapes: {node.input_shapes}."
                
                comm_group_size, num_comm_nodes = self._get_comm_group_size_and_count(None, parallelism_plan, "pp", cur_stage_index)
                p2p_numel = np.prod(node.input_shapes)
                comm_data_size = p2p_numel
                query_key = OfflineDataRecorder.get_query_key(
                    "p2p", None, None, None, None, None, None, num_comm_nodes, comm_group_size, comm_data_size,
                )
                node_p2p_latency = [0.0, 0.0, 0.0]  # send, recv, send_recv
                if self._profiled_data is not None and query_key in self._profiled_data:
                    if not parallelism_plan.use_many_to_many_p2p_offline_data:
                        # Each TP rank of the P2P sender would independently send P2P data to the corresponding 
                        # TP rank of the P2P receiver, so we scale the latency by TP degree.
                        node_p2p_latency = [
                            _lat * parallelism_plan.tensor_parallel_degree 
                                for _lat in self._profiled_data[query_key]["latency_ms"]
                        ]
                        node_p2p_latency[0] = node_p2p_latency[0] * parallelism_plan.forced_p2p_latency_scale_factor[0]
                        node_p2p_latency[1] = node_p2p_latency[1] * parallelism_plan.forced_p2p_latency_scale_factor[0]
                        node_p2p_latency[2] = node_p2p_latency[2] * parallelism_plan.forced_p2p_latency_scale_factor[1]
                    else:
                        # Many-to-many P2P communication profiled data is used directly
                        node_p2p_latency = self._profiled_data[query_key]["latency_ms"]
                else:
                    raise ValueError(f"P2P communication query key {query_key} not found " + 
                                        f"in profiled data for P2P latency estimation.")
                    logger.warning(f"Query key {query_key} not found in profiled data for P2P latency estimation, " + 
                                    f"using default latency {node_p2p_latency}ms.")
                
                p2p_latencies[cur_stage_index] = node_p2p_latency
                cur_stage_index = node.stage_index

        return p2p_latencies

    def _model_e2e_pipeline_latency_with_oom_check(
        self, stage_latencies: List[List[float]], grad_sync_latencies: List[float], p2p_latencies: List[List[float]],
        parallelism_plan: ParallelismPlan, only_forward: bool = False,
    ) -> Optional[float]:
        """ Compute model end-to-end pipeline latency with OOM check. """
        
        if parallelism_plan.pipeline_type == "1f1b":
            return self._model_e2e_pipeline_latency_with_oom_check_1f1b_schedule(
                stage_latencies, grad_sync_latencies, p2p_latencies, parallelism_plan, only_forward,
            )
        else:
            raise ValueError(f"Pipeline type {parallelism_plan.pipeline_type} is not supported yet.")
    
    def _model_e2e_pipeline_latency_with_oom_check_1f1b_schedule(
        self, stage_latencies: List[List[float]], grad_sync_latencies: List[float], p2p_latencies: List[List[float]],
        parallelism_plan: ParallelismPlan, only_forward: bool = False,
    ) -> Optional[float]:
        """ 1F1B pipeline schedule. 

        An example with 2 stages (2 fw + 2 bw) and 2 microbatches:

                   Warmup |         Steady          | Drain
        clock num    0    |   1     2     3     4   |   5
        ---------  -----  | ----- ----- ----- ----- | -----
         stage 0   (0,0)  | (0,1)       (0,-1)       | (0,-2)
         stage 1          | (1,0) (1,-1) (1,1) (1,-2) |

        where `(i,j)` denotes stage `i` executes forward micro-batch `j` when `j >= 0`,
        and denotes stage `i` executes backward micro-batch `-j - 1` when `j < 0`.
        """

        homo_p2p_latency = all([p2p_latencies[i][0] == p2p_latencies[i + 1][0] for i in range(len(p2p_latencies) - 1)])
        num_microbatches = parallelism_plan.num_microbatches
        num_stages = parallelism_plan.pipeline_parallel_degree
        overlap_p2p_comm = parallelism_plan.pipeline_overlap_p2p_comm
        assert not overlap_p2p_comm, "P2P communication overlapping with computation is not currently supported yet."

        if only_forward:
            # If only forward pass is profiled, we only consider the steady phase.
            fw_lats = [_l[0] for _l in stage_latencies]
            if not overlap_p2p_comm:
                for i in range(len(p2p_latencies)):
                    fw_lats[i + 1] += p2p_latencies[i][0]   # Only send
            else:
                raise NotImplementedError

            t_fw = np.max(fw_lats) * (num_microbatches - 1) + np.sum(fw_lats)
            return t_fw

        if num_stages == 2 and len(p2p_latencies) == 1:
            # Model the non-overlapping two-stage 1F1B exchange sequence.
            # The first exchange is forward-only, the middle exchanges
            # carry an activation and a gradient, and the last is backward-only.
            f0, b0 = stage_latencies[0][:2]
            f1, b1 = stage_latencies[1][:2]
            send_activation, send_gradient, exchange = p2p_latencies[0][:3]
            stage1_work = f1 + b1

            latency = f0 + send_activation
            if num_microbatches == 1:
                latency += stage1_work
            else:
                # Stage 0 can do one extra forward before it needs gradient 0.
                latency += max(f0, stage1_work) + exchange
                latency += (num_microbatches - 2) * (max(f0 + b0, stage1_work) + exchange)
                # After the final bidirectional exchange, stage 0 can do
                # its penultimate backward while stage 1 handles the last batch.
                latency += max(b0, stage1_work)

            return latency + send_gradient + b0 + np.max(grad_sync_latencies)

        
        # We prepend all recv latencies to the corresponded stage latencies
        # Each send-recv pair of stage i and i + 1 is half-sharded for each.

        # Warmup phase
        warmup_latency = np.sum([stage_latencies[i][0] for i in range(num_stages - 1)])
        warmup_latency += np.sum([p2p_latencies[i][0] for i in range(num_stages - 1)])

        # Steady phase
        if homo_p2p_latency:
            # Here, we assume perfect load balancing across pipeline stages. Therefore, we use 
            # the last stage's latency refer to DynaPipe's Figure 10.
            steady_latency = num_microbatches * (stage_latencies[-1][0] + stage_latencies[-1][1]) + \
            (num_microbatches - 1) * (p2p_latencies[-1][2] if len(p2p_latencies) > 0 else 0.0)
        else:
            # We treat the maximum (and the lastest) inter-node communication receiver stage as the bottleneck
            # For example, if we have 8 stages (stage 0-7) and 4 nodes (node 0-3), we treat stage 6 as the 
            # bottleneck of the steady phase.
            assert (
                parallelism_plan.pipeline_parallel_degree > global_configs.num_nodes and
                parallelism_plan.pipeline_parallel_degree % global_configs.num_nodes == 0
            )
            num_pp_groups_per_node = parallelism_plan.pipeline_parallel_degree // global_configs.num_nodes
            max_stage_index = parallelism_plan.pipeline_parallel_degree - num_pp_groups_per_node
            # Here, we use send-recv (i.e., send_next, recv_next) to estimate the complex combination of 
            # send_next/send_recv/recv_next/recv_prev. 
            steady_latency = num_microbatches * \
                (stage_latencies[max_stage_index][0] + stage_latencies[max_stage_index][1]) + \
                (num_microbatches - 1) * (p2p_latencies[max_stage_index - 1][2] if len(p2p_latencies) > 0 else 0.0)
        
        # Drain phase
        drain_latency = np.sum([stage_latencies[i][1] for i in range(num_stages - 1)]) + np.max(grad_sync_latencies)
        drain_latency += np.sum([p2p_latencies[i][1] for i in range(num_stages - 1)])

        return (warmup_latency + steady_latency + drain_latency)
