#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>
#include <vector>

std::vector<at::Tensor> taa_topk_cuda_forward(
    at::Tensor indices,
    at::Tensor index_map,
    at::Tensor features,
    at::Tensor window_offsets,
    int64_t temporal_dilation,
    int64_t topk
);

std::vector<at::Tensor> forward(
    at::Tensor indices,
    at::Tensor index_map,
    at::Tensor features,
    at::Tensor window_offsets,
    int64_t temporal_dilation,
    int64_t topk
) {
    TORCH_CHECK(indices.is_cuda(), "indices must be a CUDA tensor");
    TORCH_CHECK(index_map.is_cuda(), "index_map must be a CUDA tensor");
    TORCH_CHECK(features.is_cuda(), "features must be a CUDA tensor");
    TORCH_CHECK(window_offsets.is_cuda(), "window_offsets must be a CUDA tensor");

    TORCH_CHECK(indices.scalar_type() == at::kInt, "indices must be torch.int32");
    TORCH_CHECK(index_map.scalar_type() == at::kInt, "index_map must be torch.int32, with invalid value -1");
    TORCH_CHECK(features.is_floating_point(), "features must be a floating point tensor");
    TORCH_CHECK(window_offsets.scalar_type() == at::kInt, "window_offsets must be torch.int32");

    TORCH_CHECK(indices.dim() == 2 && indices.size(1) == 4, "indices must have shape [N, 4]");
    TORCH_CHECK(index_map.dim() == 4, "index_map must have shape [B, T, H, W]");
    TORCH_CHECK(features.dim() == 2 && features.size(0) == indices.size(0), "features must have shape [N, C]");
    TORCH_CHECK(window_offsets.dim() == 2 && window_offsets.size(1) == 2, "window_offsets must have shape [O, 2]");
    TORCH_CHECK(topk > 0, "topk must be > 0");
    TORCH_CHECK(temporal_dilation > 0, "temporal_dilation must be > 0");

    return taa_topk_cuda_forward(
        indices.contiguous(),
        index_map.contiguous(),
        features.contiguous(),
        window_offsets.contiguous(),
        temporal_dilation,
        topk
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "Feature-distance prev/next top-k forward CUDA for Trajectory Aggregation Attention");
}
