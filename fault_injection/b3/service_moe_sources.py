"""Source pins for the two reviewed AllGather routes on the paired A2/A3 images."""

SOURCES = {
    "q4": {
        "vllm.model_executor.layers.fused_moe.router.base_router": "ecc25fd904498d16e8658cd22f642f2d7600d0d5a7be8d07273664e69aef9043",
        "vllm_ascend.device.device_op": "3cf0a262953fe54beee3f86ab4bec8c7868fcc58731ef4a5d6dac92b0a2086a8",
        "vllm_ascend.ops.fused_moe.moe_comm_method": "5c10acb1b3a8907e55e5140c3475ca0e6af6de29dd857caaf3143ec0556f7ad0",
        "vllm_ascend.ops.fused_moe.routed_experts": "b8e1e8b222eca58de3edaa0a5f7f758b2d5bcee29538c096da7fe693f68a3147",
        "vllm_ascend.ops.fused_moe.fused_moe": "a8201b73c54908c183b2647f70b0b7dc53bab3d84341f6a3b5a5a80f7e2c4666",
        "vllm_ascend.ops.fused_moe.router.fused_topk_router": "38029a40287ff2c53f6cc57f3805cb613e5bf2090c12e03c7de166a9b3dd7ccd",
        "vllm_ascend.ops.fused_moe.router.grouped_topk_router": "c938852d62a3e9488ee9c08b713cf6bc86c5b52b1312f7ed6b14a1a2fcc1db7a",
        "vllm_ascend.ops.fused_moe.token_dispatcher": "56fbb77ac5994cfe92cef6fc843a806dde53f85fccdb4e7525f3242c47f84ff7",
        "vllm_ascend.ops.fused_moe.dataclass.token_dispatcher": "9f0841fcea304267b39a3c2bdfdace3177185ec1497055d083d06e0dd4e28284",
        "vllm_ascend.ops.fused_moe.prepare_finalize": "9aa06a2d841b8e2cb54fb66c5a760a35ea04870ad78bf02252c7593e8eaf95b1",
        "vllm_ascend.quantization.method_adapters": "ef51d0f5a15b59017ab802a0b3c2a77b79cc70490a4ff21ce341960947e74c42",
        "vllm_ascend.quantization.methods.w4a8.w4a8": "b838548b62225922576724353b42323a4a4ec4347af9e5945d690f5e6620ee4a",
        "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic": "a3dcd027ac0fd2b1919681b59333477a7b3cb808c58db026808316be27532b01"
    },
    "v41": {
        "vllm.model_executor.layers.fused_moe.router.base_router": "c909924fcfa461ccdaa6290d215d4d35bd4062fb02feeb23619b234da993f6bf",
        "vllm_ascend.device.device_op": "2a2512595a08b1fd58f69772cf3cc830c0b62f702365f80160c7fa6df3981a5d",
        "vllm_ascend.ops.fused_moe.moe_comm_method": "5be213bfe265f8c6240fb111bbb2a0b1edfdf7920e3d5966a159651e13b3b494",
        "vllm_ascend.ops.fused_moe.routed_experts": "39adcab85a576c27b02d92dbf68837dd808b4b2ac1d76f7e95a4597ffc3b0982",
        "vllm_ascend.ops.fused_moe.fused_moe": "d4dfab36e66bd0a2ab9d78b9a867335adfc8cf0c418c93b34f5ccef63df00e27",
        "vllm_ascend.ops.fused_moe.router.fused_topk_router": "06c47fd91e8c36f6f5465cea0b32a184280f842833c2bff27a18fc6d17fcb838",
        "vllm_ascend.ops.fused_moe.router.grouped_topk_router": "c938852d62a3e9488ee9c08b713cf6bc86c5b52b1312f7ed6b14a1a2fcc1db7a",
        "vllm_ascend.ops.fused_moe.token_dispatcher": "1638f673bd4ed58af2e996c20a0197a076e5f6ba7420eba447f0ee75430d96a5",
        "vllm_ascend.ops.fused_moe.dataclass.token_dispatcher": "9f0841fcea304267b39a3c2bdfdace3177185ec1497055d083d06e0dd4e28284",
        "vllm_ascend.ops.fused_moe.prepare_finalize": "50af2e56317d71606aaa5627547eff9e0e54fef8b0521667cf039f30ef361a91",
        "vllm_ascend.quantization.method_adapters": "341d93cae5774414a810444a50eb752cd425330156f404d1b9a10381e6bc0138",
        "vllm_ascend.quantization.methods.w4a8.w4a8": "8e189bbc84e741872cfcc3a1ddd01412fd508790784fbf9e083056eff42ad673",
        "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic": "8314754de99ed2ad1be71e75a2ae25eade6db43ea1542b32c0ea76d207b27e9f"
    }
}
