"""Bind actual Torch attention/numerical settings before conditional decoding.

Core identity/probability gates and Round13 §4.2. MultiheadAttention can select
its native inference path only for the frozen role; gradient-enabled editor
uses another path. A worker may EXPLICITLY choose mha fastpath False to share
the ordinary SDPA route. This class only checks/binds the selected settings;
it does not change defaults or certify equality without a measured comparison.
"""
import copy
import hashlib
import inspect
from pathlib import Path
import torch

from action_units_v2 import digest


class DecoderNumericalHeld(RuntimeError):pass


def capture():
    return {'schema':'torch-decoder-numerical-profile/1','torch_version':str(torch.__version__),
        'torch_git_version':torch.version.git_version,'torch_cuda_build':torch.version.cuda,
        'mha_class_source_sha256':hashlib.sha256(Path(inspect.getfile(torch.nn.MultiheadAttention)).read_bytes()).hexdigest(),
        'attention_functional_source_sha256':hashlib.sha256(Path(inspect.getfile(torch.nn.functional.multi_head_attention_forward)).read_bytes()).hexdigest(),
        'mha_fastpath_enabled':torch.backends.mha.get_fastpath_enabled(),
        'autocast':{device:{'enabled':torch.is_autocast_enabled(device),
            'dtype':str(torch.get_autocast_dtype(device))} for device in ('cpu','cuda')},
        'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
        'fp16_matmul_reduced_precision_reduction':torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        'bf16_matmul_reduced_precision_reduction':torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        'math_sdp_fp16_bf16_reduction':torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
        'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
        'cudnn_deterministic':torch.backends.cudnn.deterministic,
        'cudnn_benchmark':torch.backends.cudnn.benchmark,
        'float32_matmul_precision':torch.get_float32_matmul_precision(),
        'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
        'flash_sdp_enabled':torch.backends.cuda.flash_sdp_enabled(),
        'mem_efficient_sdp_enabled':torch.backends.cuda.mem_efficient_sdp_enabled(),
        'math_sdp_enabled':torch.backends.cuda.math_sdp_enabled(),
        'cudnn_sdp_enabled':torch.backends.cuda.cudnn_sdp_enabled(),
        'source_sha256':{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
            for n in ('__init__.py','numeric.py')},
        'scope':'selected process numerical flags/source; not full wheel attestation or measured equality',
        'global_defaults_changed_by_this_provider':False}


class DecoderNumericalProfile:
    def __init__(self,*,mha_fastpath_enabled):
        if type(mha_fastpath_enabled) is not bool:raise ValueError('explicit Boolean MHA profile required')
        self.identity=capture()
        if self.identity['mha_fastpath_enabled'] is not mha_fastpath_enabled:
            raise DecoderNumericalHeld('selected explicit MHA profile does not match actual worker setting')
        self._sha=digest(self.identity)

    @property
    def sha256(self):return self._sha

    def verify(self):
        if digest(self.identity)!=self._sha or capture()!=self.identity:
            raise DecoderNumericalHeld('decoder attention flags/library source/numerical profile drifted')
        return copy.deepcopy(self.identity)
