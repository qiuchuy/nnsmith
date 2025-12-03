from __future__ import annotations

import os
import pickle
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from nnsmith.abstract.dtype import DType
from nnsmith.abstract.op import AbsOpBase
from nnsmith.abstract.tensor import AbsTensor
from nnsmith.gir import GraphIR
from nnsmith.materialize import Model, Oracle
from nnsmith.materialize.torch import TorchModel


# Dictionary of operator variants: op_name -> list of (variant_suffix, inline_code_template)
# Inline code templates use {input}, {output}, {size}, etc. as placeholders
OPERATOR_VARIANTS = {
    "Add": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = {input1}[_i] + {input2}[_i]; }}",
        ),
        (
            "_v1",
            """{{ int _i; int _unroll = {size} & ~3;
            for (_i = 0; _i < _unroll; _i += 4) {{
                {output}[_i] = {input1}[_i] + {input2}[_i];
                {output}[_i+1] = {input1}[_i+1] + {input2}[_i+1];
                {output}[_i+2] = {input1}[_i+2] + {input2}[_i+2];
                {output}[_i+3] = {input1}[_i+3] + {input2}[_i+3];
            }}
            for (; _i < {size}; _i++) {{ {output}[_i] = {input1}[_i] + {input2}[_i]; }}
        }}""",
        ),
        (
            "_v2",
            """{{ int _i;
            for (_i = 0; _i <= {size} - 8; _i += 8) {{
                {output}[_i] = {input1}[_i] + {input2}[_i];
                {output}[_i+1] = {input1}[_i+1] + {input2}[_i+1];
                {output}[_i+2] = {input1}[_i+2] + {input2}[_i+2];
                {output}[_i+3] = {input1}[_i+3] + {input2}[_i+3];
                {output}[_i+4] = {input1}[_i+4] + {input2}[_i+4];
                {output}[_i+5] = {input1}[_i+5] + {input2}[_i+5];
                {output}[_i+6] = {input1}[_i+6] + {input2}[_i+6];
                {output}[_i+7] = {input1}[_i+7] + {input2}[_i+7];
            }}
            for (; _i < {size}; _i++) {{ {output}[_i] = {input1}[_i] + {input2}[_i]; }}
        }}""",
        ),
    ],
    "Sub": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = {input1}[_i] - {input2}[_i]; }}",
        ),
        (
            "_v1",
            """{{ int _i; int _unroll = {size} & ~3;
            for (_i = 0; _i < _unroll; _i += 4) {{
                {output}[_i] = {input1}[_i] - {input2}[_i];
                {output}[_i+1] = {input1}[_i+1] - {input2}[_i+1];
                {output}[_i+2] = {input1}[_i+2] - {input2}[_i+2];
                {output}[_i+3] = {input1}[_i+3] - {input2}[_i+3];
            }}
            for (; _i < {size}; _i++) {{ {output}[_i] = {input1}[_i] - {input2}[_i]; }}
        }}""",
        ),
    ],
    "Mul": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = {input1}[_i] * {input2}[_i]; }}",
        ),
        (
            "_v1",
            """{{ int _i; int _unroll = {size} & ~3;
            for (_i = 0; _i < _unroll; _i += 4) {{
                {output}[_i] = {input1}[_i] * {input2}[_i];
                {output}[_i+1] = {input1}[_i+1] * {input2}[_i+1];
                {output}[_i+2] = {input1}[_i+2] * {input2}[_i+2];
                {output}[_i+3] = {input1}[_i+3] * {input2}[_i+3];
            }}
            for (; _i < {size}; _i++) {{ {output}[_i] = {input1}[_i] * {input2}[_i]; }}
        }}""",
        ),
    ],
    "Div": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = {input1}[_i] / {input2}[_i]; }}",
        ),
        (
            "_v1",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = ({input2}[_i] != 0.0f) ? ({input1}[_i] / {input2}[_i]) : 0.0f; }}",
        ),
    ],
    "ReLU": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = fmaxf(0.0f, {input}[_i]); }}",
        ),
        (
            "_v1",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = {input}[_i] * ({input}[_i] > 0.0f); }}",
        ),
        (
            "_v2",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = ({input}[_i] > 0.0f) ? {input}[_i] : 0.0f; }}",
        ),
    ],
    "Sigmoid": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = 1.0f / (1.0f + expf(-{input}[_i])); }}",
        ),
        (
            "_v1",
            """for (int _i = 0; _i < {size}; _i++) {{
            float _xi = {input}[_i];
            if (_xi > 5.0f) {{ {output}[_i] = 1.0f; }}
            else if (_xi < -5.0f) {{ {output}[_i] = 0.0f; }}
            else {{ {output}[_i] = 0.5f + 0.25f * _xi - 0.025f * _xi * _xi * _xi; }}
        }}""",
        ),
        (
            "_v2",
            """for (int _i = 0; _i < {size}; _i++) {{
            float _xi = {input}[_i];
            if (_xi < -6.0f) {{ {output}[_i] = 0.0f; }}
            else if (_xi > 6.0f) {{ {output}[_i] = 1.0f; }}
            else {{ {output}[_i] = (_xi + 6.0f) / 12.0f; }}
        }}""",
        ),
    ],
    "Tanh": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = tanhf({input}[_i]); }}",
        ),
        (
            "_v1",
            """for (int _i = 0; _i < {size}; _i++) {{
            float _e2x = expf(2.0f * {input}[_i]);
            {output}[_i] = (_e2x - 1.0f) / (_e2x + 1.0f);
        }}""",
        ),
    ],
    "Exp": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = expf({input}[_i]); }}",
        ),
        (
            "_v1",
            """for (int _i = 0; _i < {size}; _i++) {{
            float _xi = {input}[_i];
            if (_xi > 88.0f) {{ {output}[_i] = 3.402823e+38f; }}
            else if (_xi < -88.0f) {{ {output}[_i] = 0.0f; }}
            else {{ {output}[_i] = expf(_xi); }}
        }}""",
        ),
    ],
    "Log": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = logf({input}[_i]); }}",
        ),
        (
            "_v1",
            """for (int _i = 0; _i < {size}; _i++) {{
            float _xi = {input}[_i];
            {output}[_i] = (_xi <= 0.0f) ? -87.0f : logf(_xi);
        }}""",
        ),
    ],
    "Sqrt": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = sqrtf({input}[_i]); }}",
        ),
        (
            "_v1",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = ({input}[_i] >= 0.0f) ? sqrtf({input}[_i]) : 0.0f; }}",
        ),
    ],
    "Neg": [
        ("", "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = -{input}[_i]; }}"),
    ],
    "Abs": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = fabsf({input}[_i]); }}",
        ),
    ],
    "Sin": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = sinf({input}[_i]); }}",
        ),
    ],
    "Cos": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = cosf({input}[_i]); }}",
        ),
    ],
    "Tan": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = tanf({input}[_i]); }}",
        ),
    ],
    "Pow": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = powf({input1}[_i], {input2}[_i]); }}",
        ),
    ],
    "GELU": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = 0.5f * {input}[_i] * (1.0f + tanhf({input}[_i] * 0.70710678f)); }}",
        ),
        (
            "_v1",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = 0.5f * {input}[_i] * (1.0f + erff({input}[_i] * 0.70710678f)); }}",
        ),
    ],
    "Softmax": [
        (
            "",
            """{{
            float _max_val = {input}[0];
            for (int _i = 1; _i < {size}; _i++) {{ if ({input}[_i] > _max_val) _max_val = {input}[_i]; }}
            float _sum = 0.0f;
            for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = expf({input}[_i] - _max_val); _sum += {output}[_i]; }}
            for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] /= _sum; }}
        }}""",
        ),
    ],
    "MatMul": [
        (
            "",
            """{{
            for (int _i = 0; _i < {M} * {N}; _i++) {{ {output}[_i] = 0.0f; }}
            for (int _i = 0; _i < {M}; _i++) {{
                for (int _j = 0; _j < {N}; _j++) {{
                    for (int _k = 0; _k < {K}; _k++) {{
                        {output}[_i * {N} + _j] += {input1}[_i * {K} + _k] * {input2}[_k * {N} + _j];
                    }}
                }}
            }}
        }}""",
        ),
        (
            "_v1",
            """{{
            const int _BLOCK = 32;
            for (int _i = 0; _i < {M} * {N}; _i++) {{ {output}[_i] = 0.0f; }}
            for (int _i = 0; _i < {M}; _i += _BLOCK) {{
                for (int _j = 0; _j < {N}; _j += _BLOCK) {{
                    for (int _k = 0; _k < {K}; _k += _BLOCK) {{
                        int _i_max = (_i + _BLOCK < {M}) ? _i + _BLOCK : {M};
                        int _j_max = (_j + _BLOCK < {N}) ? _j + _BLOCK : {N};
                        int _k_max = (_k + _BLOCK < {K}) ? _k + _BLOCK : {K};
                        for (int _ii = _i; _ii < _i_max; _ii++) {{
                            for (int _jj = _j; _jj < _j_max; _jj++) {{
                                for (int _kk = _k; _kk < _k_max; _kk++) {{
                                    {output}[_ii * {N} + _jj] += {input1}[_ii * {K} + _kk] * {input2}[_kk * {N} + _jj];
                                }}
                            }}
                        }}
                    }}
                }}
            }}
        }}""",
        ),
        (
            "_v2",
            """{{
            for (int _i = 0; _i < {M} * {N}; _i++) {{ {output}[_i] = 0.0f; }}
            for (int _i = 0; _i < {M}; _i++) {{
                for (int _k = 0; _k < {K}; _k++) {{
                    float _aik = {input1}[_i * {K} + _k];
                    for (int _j = 0; _j < {N}; _j++) {{
                        {output}[_i * {N} + _j] += _aik * {input2}[_k * {N} + _j];
                    }}
                }}
            }}
        }}""",
        ),
    ],
    # Shape operations
    "Reshape": [
        ("", "memcpy({output}, {input}, {size} * sizeof(float));"),
    ],
    "Flatten": [
        ("", "memcpy({output}, {input}, {size} * sizeof(float));"),
    ],
    "Squeeze": [
        ("", "memcpy({output}, {input}, {size} * sizeof(float));"),
    ],
    "Unsqueeze": [
        ("", "memcpy({output}, {input}, {size} * sizeof(float));"),
    ],
    "Expand": [
        (
            "",
            "for (int _i = 0; _i < {output_size}; _i++) {{ {output}[_i] = {input}[_i % {input_size}]; }}",
        ),
    ],
    # More unary operations
    "Round": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = roundf({input}[_i]); }}",
        ),
    ],
    "Floor": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = floorf({input}[_i]); }}",
        ),
    ],
    "Ceil": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = ceilf({input}[_i]); }}",
        ),
    ],
    "Reciprocal": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = ({input}[_i] != 0.0f) ? 1.0f / {input}[_i] : 0.0f; }}",
        ),
    ],
    "Log2": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = log2f({input}[_i]); }}",
        ),
    ],
    "Asin": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = asinf({input}[_i]); }}",
        ),
    ],
    "Acos": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = acosf({input}[_i]); }}",
        ),
    ],
    "Atan": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = atanf({input}[_i]); }}",
        ),
    ],
    # Activation functions
    "LeakyReLU": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = ({input}[_i] >= 0.0f) ? {input}[_i] : 0.01f * {input}[_i]; }}",
        ),
    ],
    "Clip": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ float _v = {input}[_i]; {output}[_i] = _v < {min_val} ? {min_val} : (_v > {max_val} ? {max_val} : _v); }}",
        ),
    ],
    # Comparison operations
    "Min": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = ({input1}[_i] < {input2}[_i]) ? {input1}[_i] : {input2}[_i]; }}",
        ),
    ],
    "Max": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = ({input1}[_i] > {input2}[_i]) ? {input1}[_i] : {input2}[_i]; }}",
        ),
    ],
    "Greater": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = ({input1}[_i] > {input2}[_i]) ? 1.0f : 0.0f; }}",
        ),
    ],
    "Less": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = ({input1}[_i] < {input2}[_i]) ? 1.0f : 0.0f; }}",
        ),
    ],
    "Equal": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = (fabsf({input1}[_i] - {input2}[_i]) < 1e-6f) ? 1.0f : 0.0f; }}",
        ),
    ],
    # Logical operations
    "And": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = (({input1}[_i] != 0.0f) && ({input2}[_i] != 0.0f)) ? 1.0f : 0.0f; }}",
        ),
    ],
    "Or": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = (({input1}[_i] != 0.0f) || ({input2}[_i] != 0.0f)) ? 1.0f : 0.0f; }}",
        ),
    ],
    "Xor": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ int _a = {input1}[_i] != 0.0f; int _b = {input2}[_i] != 0.0f; {output}[_i] = (_a ^ _b) ? 1.0f : 0.0f; }}",
        ),
    ],
    # Reduction operations (scalar output)
    "ReduceSum": [
        (
            "",
            "{{ float _sum = 0.0f; for (int _i = 0; _i < {input_size}; _i++) {{ _sum += {input}[_i]; }} {output}[0] = _sum; }}",
        ),
    ],
    "TorchReduceSum": [
        (
            "",
            "{{ float _sum = 0.0f; for (int _i = 0; _i < {input_size}; _i++) {{ _sum += {input}[_i]; }} {output}[0] = _sum; }}",
        ),
    ],
    "ReduceMin": [
        (
            "",
            "{{ float _min = {input}[0]; for (int _i = 1; _i < {input_size}; _i++) {{ if ({input}[_i] < _min) _min = {input}[_i]; }} {output}[0] = _min; }}",
        ),
    ],
    "ReduceMax": [
        (
            "",
            "{{ float _max = {input}[0]; for (int _i = 1; _i < {input_size}; _i++) {{ if ({input}[_i] > _max) _max = {input}[_i]; }} {output}[0] = _max; }}",
        ),
    ],
    "ReduceMean": [
        (
            "",
            "{{ float _sum = 0.0f; for (int _i = 0; _i < {input_size}; _i++) {{ _sum += {input}[_i]; }} {output}[0] = _sum / {input_size}; }}",
        ),
    ],
    "ReduceProd": [
        (
            "",
            "{{ float _prod = 1.0f; for (int _i = 0; _i < {input_size}; _i++) {{ _prod *= {input}[_i]; }} {output}[0] = _prod; }}",
        ),
    ],
    "ArgMin": [
        (
            "",
            "{{ int _idx = 0; float _min = {input}[0]; for (int _i = 1; _i < {input_size}; _i++) {{ if ({input}[_i] < _min) {{ _min = {input}[_i]; _idx = _i; }} }} {output}[0] = (float)_idx; }}",
        ),
    ],
    "ArgMax": [
        (
            "",
            "{{ int _idx = 0; float _max = {input}[0]; for (int _i = 1; _i < {input_size}; _i++) {{ if ({input}[_i] > _max) {{ _max = {input}[_i]; _idx = _i; }} }} {output}[0] = (float)_idx; }}",
        ),
    ],
    # Cast operations
    "CastF32": [
        ("", "memcpy({output}, {input}, {size} * sizeof(float));"),
    ],
    "CastF64": [
        ("", "memcpy({output}, {input}, {size} * sizeof(float));"),
    ],
    "CastI32": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = (float)((int32_t)roundf({input}[_i])); }}",
        ),
    ],
    "CastI64": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = (float)((int64_t){input}[_i]); }}",
        ),
    ],
    "CastBool": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = ({input}[_i] != 0.0f) ? 1.0f : 0.0f; }}",
        ),
    ],
    # Triangular operations
    "Triu": [
        (
            "",
            "for (int _i = 0; _i < {rows}; _i++) {{ for (int _j = 0; _j < {cols}; _j++) {{ {output}[_i * {cols} + _j] = (_j >= _i) ? {input}[_i * {cols} + _j] : 0.0f; }} }}",
        ),
    ],
    "Tril": [
        (
            "",
            "for (int _i = 0; _i < {rows}; _i++) {{ for (int _j = 0; _j < {cols}; _j++) {{ {output}[_i * {cols} + _j] = (_j <= _i) ? {input}[_i * {cols} + _j] : 0.0f; }} }}",
        ),
    ],
    # Padding operations
    "ConstPad": [
        (
            "",
            "memcpy({output}, {input}, {input_size} * sizeof(float)); for (int _i = {input_size}; _i < {output_size}; _i++) {{ {output}[_i] = 0.0f; }}",
        ),
    ],
    "ReplicatePad": [
        (
            "",
            "for (int _i = 0; _i < {output_size}; _i++) {{ {output}[_i] = {input}[_i < {input_size} ? _i : {input_size} - 1]; }}",
        ),
    ],
    "ReflectPad": [
        (
            "",
            "memcpy({output}, {input}, {input_size} * sizeof(float)); for (int _i = {input_size}; _i < {output_size}; _i++) {{ {output}[_i] = 0.0f; }}",
        ),
    ],
    # Constant
    "Constant": [
        ("", "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = 0.0f; }}"),
    ],
    # Where (ternary)
    "Where": [
        (
            "",
            "for (int _i = 0; _i < {size}; _i++) {{ {output}[_i] = ({cond}[_i] != 0.0f) ? {input1}[_i] : {input2}[_i]; }}",
        ),
    ],
}


class CModel(Model):
    """C model that emits C code for neural network operators."""

    def __init__(
        self, ir: GraphIR, inline_rate: float = 0.3, enable_variants: bool = True
    ):
        super().__init__()
        self.ir = ir
        self.inline_rate = inline_rate  # Percentage of functions to inline (0.0-1.0)
        self.enable_variants = (
            enable_variants  # Enable multiple implementation variants
        )
        # Use TorchModelCPU for oracle generation
        from nnsmith.materialize.torch import TorchModelCPU

        self.torch_model = TorchModelCPU.from_gir(ir)
        self._input_like = self.torch_model.input_like
        self._output_like = self.torch_model.output_like

        # Track which operators should be inlined for this model instance
        self._inline_decisions = {}

    @property
    def input_like(self) -> Dict[str, AbsTensor]:
        return self._input_like

    @property
    def output_like(self) -> Dict[str, AbsTensor]:
        return self._output_like

    def _should_inline(self, op_id: str) -> bool:
        """Determine if a function should be inlined based on inline_rate."""
        if op_id not in self._inline_decisions:
            self._inline_decisions[op_id] = random.random() < self.inline_rate
        return self._inline_decisions[op_id]

    def _get_variant(self, op_name: str) -> Tuple[str, str]:
        """Get a variant implementation for an operator.
        Returns (variant_suffix, inline_code_template)
        """
        if not self.enable_variants or op_name not in OPERATOR_VARIANTS:
            # Return default variant
            if op_name in OPERATOR_VARIANTS:
                return OPERATOR_VARIANTS[op_name][0]
            return ("", None)

        variants = OPERATOR_VARIANTS[op_name]
        return random.choice(variants)

    @classmethod
    def from_gir(
        cls,
        ir: GraphIR,
        inline_rate: float = 0.3,
        enable_variants: bool = True,
        **kwargs,
    ) -> "CModel":
        return cls(ir, inline_rate=inline_rate, enable_variants=enable_variants)

    @classmethod
    def load(cls, path) -> "CModel":
        with open(path, "rb") as f:
            ir = pickle.load(f)
        return cls(ir)

    def dump(self, path) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.ir, f)

    @property
    def native_model(self) -> GraphIR:
        return self.ir

    @staticmethod
    def name_suffix() -> str:
        return ".cmodel"

    def refine_weights(self) -> None:
        # C model doesn't need weight refinement
        pass

    def make_oracle(self) -> Oracle:
        return self.torch_model.make_oracle()

    @staticmethod
    def operators() -> List[type[AbsOpBase]]:
        return TorchModel.operators()

    @property
    def import_libs(self) -> List[str]:
        return [
            "#include <stdio.h>",
            "#include <stdlib.h>",
            "#include <string.h>",
            "#include <math.h>",
            "#include <time.h>",
            "#include <stdbool.h>",
            '#include "ops.h"',
        ]

    def emit_def(self, mod_name: str, mod_cls: str) -> str:
        """Emit C function definitions for all operators in the graph."""
        return self._emit_operator_functions(mod_name)

    def emit_run(self, out_name: str, mod_name: str, inp_name: str) -> str:
        """Emit C code to run the computational graph."""
        return self._emit_graph_execution(out_name, mod_name, inp_name)

    def emit_weight(self, mod_name: str, path: Optional[os.PathLike] = None) -> str:
        """Emit C code to initialize model weights."""
        return self._emit_weight_initialization(mod_name, path)

    def emit_input(self, inp_name: str, path: Optional[os.PathLike] = None) -> str:
        """Emit C code to initialize input tensors."""
        return self._emit_input_initialization(inp_name, path)

    def _emit_operator_functions(self, mod_name: str) -> str:
        """Generate C function implementations with inline control and variants.

        Note: All operator implementations are in ops.h, which is included in import_libs.
        This method returns empty string as no additional function definitions are needed.
        """
        return ""

    def _emit_graph_execution(self, out_name: str, mod_name: str, inp_name: str) -> str:
        """Generate the main computational graph execution code by traversing GraphIR."""
        execution_code = []

        # Count inputs and outputs
        num_inputs = len(self.input_like)
        num_outputs = len(self.output_like)

        # Map variable names to tensor indices
        var_to_tensor_idx = {}
        tensor_counter = 0
        variable_declarations = []
        shape_declarations = []

        execution_code.append(
            f"""
// Graph execution for {mod_name}
// Inline rate: {self.inline_rate * 100:.1f}%, Variants enabled: {self.enable_variants}
void {mod_name}_forward(float** inputs, float** outputs,
                       const int** input_shapes, const int** output_shapes,
                       const int* input_ndims, const int* output_ndims) {{
    // inputs[0..{num_inputs-1}]: input tensor data (raw pointers)
    // outputs[0..{num_outputs-1}]: output tensor data (raw pointers)
    // Shape information is passed separately
"""
        )

        # Add input mapping with individual variable declarations
        input_idx = 0
        for inst in self.ir.insts:
            if (
                hasattr(inst.iexpr.op, "__class__")
                and inst.iexpr.op.__class__.__name__ == "Input"
            ):
                var_name = f"v_{tensor_counter}"
                shape_name = f"v_{tensor_counter}_shape"
                ndim_name = f"v_{tensor_counter}_ndim"

                variable_declarations.append(f"    float* {var_name};")
                shape_declarations.append(f"    int {shape_name}[4];")
                shape_declarations.append(f"    int {ndim_name};")

                var_shape = self.ir.vars[inst.retval()].shape
                execution_code.append(
                    f"""
    // Input {var_name}
    {var_name} = inputs[{input_idx}];
    {shape_name}[0] = {var_shape[0] if len(var_shape) > 0 else 1};
    {shape_name}[1] = {var_shape[1] if len(var_shape) > 1 else 1};
    {shape_name}[2] = {var_shape[2] if len(var_shape) > 2 else 1};
    {shape_name}[3] = {var_shape[3] if len(var_shape) > 3 else 1};
    {ndim_name} = {len(var_shape)};
"""
                )
                var_to_tensor_idx[inst.retval()] = tensor_counter
                input_idx += 1
                tensor_counter += 1

        # Generate computation for each instruction
        for inst in self.ir.insts:
            op_name = inst.iexpr.op.__class__.__name__

            # Skip Input operations as they're handled above
            if op_name == "Input":
                continue

            # Get input tensor indices
            input_tensor_indices = []
            for arg in inst.iexpr.args:
                if arg in var_to_tensor_idx:
                    input_tensor_indices.append(var_to_tensor_idx[arg])
                else:
                    execution_code.append(
                        f"    // WARNING: Variable {arg} not found, using -1 as placeholder\n"
                    )
                    input_tensor_indices.append(-1)

            # Get output tensor info
            output_var = f"v_{tensor_counter}"
            output_shape_name = f"v_{tensor_counter}_shape"
            output_ndim_name = f"v_{tensor_counter}_ndim"
            output_shape = self.ir.vars[inst.retval()].shape
            output_size = int(np.prod(output_shape))
            output_ndims = len(output_shape)

            # Add variable declarations for this tensor
            variable_declarations.append(f"    float* {output_var};")
            shape_declarations.append(f"    int {output_shape_name}[4];")
            shape_declarations.append(f"    int {output_ndim_name};")

            # Allocate output tensor
            execution_code.append(
                f"""
    // Allocate {output_var} (operation: {op_name})
    {output_var} = (float*)malloc({output_size} * sizeof(float));
    {output_shape_name}[0] = {output_shape[0] if len(output_shape) > 0 else 1};
    {output_shape_name}[1] = {output_shape[1] if len(output_shape) > 1 else 1};
    {output_shape_name}[2] = {output_shape[2] if len(output_shape) > 2 else 1};
    {output_shape_name}[3] = {output_shape[3] if len(output_shape) > 3 else 1};
    {output_ndim_name} = {output_ndims};
"""
            )

            # Generate operation-specific code
            op_id = f"{op_name}_{tensor_counter}"
            should_inline = self._should_inline(op_id)

            if len(input_tensor_indices) > 0 and all(
                idx >= 0 for idx in input_tensor_indices
            ):
                first_input_idx = input_tensor_indices[0]
                first_input_var = f"v_{first_input_idx}"

                # Get variant for this operation
                variant_suffix, inline_template = self._get_variant(op_name)

                # Generate code based on inline decision
                op_code = self._generate_op_code(
                    op_name,
                    output_var,
                    first_input_var,
                    input_tensor_indices,
                    output_size,
                    output_shape,
                    inst,
                    should_inline,
                    variant_suffix,
                    inline_template,
                )
                execution_code.append(op_code)

            # Map output variable to tensor index
            var_to_tensor_idx[inst.retval()] = tensor_counter
            tensor_counter += 1

        # Build the final execution code with variable declarations
        final_execution_code = []

        final_execution_code.append(
            f"""
// Graph execution for {mod_name}
// Inline rate: {self.inline_rate * 100:.1f}%, Variants enabled: {self.enable_variants}
void {mod_name}_forward(float** inputs, float** outputs,
                       const int** input_shapes, const int** output_shapes,
                       const int* input_ndims, const int* output_ndims) {{
    // inputs[0..{num_inputs-1}]: input tensor data (raw pointers)
    // outputs[0..{num_outputs-1}]: output tensor data (raw pointers)

    // Variable declarations for intermediate tensors
"""
        )

        if variable_declarations:
            final_execution_code.extend(variable_declarations)
        if shape_declarations:
            final_execution_code.extend(shape_declarations)

        # Add the rest of the execution code (without the function header)
        current_execution = "\n".join(execution_code)
        rest_of_code = current_execution.split("{", 1)[1]
        final_execution_code.append(rest_of_code)

        final_code_str = "\n".join(final_execution_code)

        # Copy outputs to output buffers
        output_idx = 0
        for var_name, tensor_spec in self.output_like.items():
            if var_name in var_to_tensor_idx:
                tensor_idx = var_to_tensor_idx[var_name]
                output_var_name = f"v_{tensor_idx}"
                out_size = int(np.prod(tensor_spec.shape))
                final_code_str += f"""
    // Copy output {var_name} to output buffer {output_idx}
    memcpy(outputs[{output_idx}], {output_var_name}, {out_size} * sizeof(float));
"""
                output_idx += 1

        # Clean up intermediate tensors
        input_count = len(self.input_like)
        cleanup_code = f"""
    // Clean up intermediate tensors (excluding input tensors)
"""
        for i in range(input_count, tensor_counter):
            var_to_clean = f"v_{i}"
            cleanup_code += (
                f"    if ({var_to_clean} != NULL) {{ free({var_to_clean}); }}\n"
            )

        final_code_str += cleanup_code + "}\n"

        # Helper function to run the model
        final_code_str += f"""
// Helper function to run the complete model
void run_{mod_name}(float** input_data, const int** input_shapes, const int* input_ndims,
                   float** output_data, const int** output_shapes, int* output_ndims) {{
    // Allocate output tensors
    for (int i = 0; i < {num_outputs}; i++) {{
        int output_size = compute_tensor_size(output_shapes[i], output_ndims[i]);
        output_data[i] = allocate_tensor(output_shapes[i], output_ndims[i]);
    }}

    // Run forward pass
    {mod_name}_forward(input_data, output_data, input_shapes, output_shapes, input_ndims, output_ndims);
}}
"""

        return final_code_str

    def _generate_op_code(
        self,
        op_name: str,
        output_var: str,
        first_input_var: str,
        input_tensor_indices: List[int],
        output_size: int,
        output_shape: tuple,
        inst,
        should_inline: bool,
        variant_suffix: str,
        inline_template: str,
    ) -> str:
        """Generate code for a single operation, either as function call or inlined."""

        code = ""
        inline_marker = "/* INLINED */" if should_inline else ""
        variant_marker = f"/* variant{variant_suffix} */" if variant_suffix else ""

        # Binary operations
        if op_name in ["Add", "Sub", "Mul", "Div", "Pow"]:
            if len(input_tensor_indices) >= 2:
                second_input_var = f"v_{input_tensor_indices[1]}"

                if should_inline and inline_template:
                    # Inline the code
                    inline_code = inline_template.format(
                        input1=first_input_var,
                        input2=second_input_var,
                        output=output_var,
                        size=output_size,
                    )
                    code = f"    {inline_marker} {variant_marker} // {op_name}\n    {inline_code}\n"
                else:
                    # Function call
                    func_name = f"op_{op_name.lower()}{variant_suffix}"
                    code = f"    {variant_marker} {func_name}({first_input_var}, {second_input_var}, {output_var}, {output_size});\n"

        # Unary operations
        elif op_name in [
            "ReLU",
            "Sigmoid",
            "Tanh",
            "Exp",
            "Log",
            "Sqrt",
            "Neg",
            "Abs",
            "Sin",
            "Cos",
            "Tan",
            "Asin",
            "Acos",
            "Atan",
            "GELU",
        ]:
            if should_inline and inline_template:
                inline_code = inline_template.format(
                    input=first_input_var, output=output_var, size=output_size
                )
                code = f"    {inline_marker} {variant_marker} // {op_name}\n    {inline_code}\n"
            else:
                func_map = {
                    "ReLU": "op_relu",
                    "Sigmoid": "op_sigmoid",
                    "Tanh": "op_tanh",
                    "Exp": "op_exp",
                    "Log": "op_log",
                    "Sqrt": "op_sqrt",
                    "Neg": "op_neg",
                    "Abs": "op_abs",
                    "Sin": "op_sin",
                    "Cos": "op_cos",
                    "Tan": "op_tan",
                    "Asin": "op_asin",
                    "Acos": "op_acos",
                    "Atan": "op_atan",
                    "GELU": "op_gelu",
                }
                func_name = (
                    f"{func_map.get(op_name, 'op_' + op_name.lower())}{variant_suffix}"
                )
                code = f"    {variant_marker} {func_name}({first_input_var}, {output_var}, {output_size});\n"

        # Softmax
        elif op_name == "Softmax":
            if should_inline and inline_template:
                inline_code = inline_template.format(
                    input=first_input_var, output=output_var, size=output_size
                )
                code = f"    {inline_marker} {variant_marker} // Softmax\n    {inline_code}\n"
            else:
                code = f"    op_softmax({first_input_var}, {output_var}, {output_size}, -1);\n"

        # MatMul
        elif op_name == "MatMul" or op_name == "PTMatMul":
            if len(input_tensor_indices) >= 2:
                second_input_var = f"v_{input_tensor_indices[1]}"

                first_input_shape = self.ir.vars[inst.iexpr.args[0]].shape
                second_input_shape = self.ir.vars[inst.iexpr.args[1]].shape

                if len(first_input_shape) >= 2 and len(second_input_shape) >= 2:
                    M = first_input_shape[-2] if len(first_input_shape) >= 2 else 1
                    K = first_input_shape[-1] if len(first_input_shape) >= 1 else 1
                    N = (
                        second_input_shape[-1]
                        if len(second_input_shape) >= 2
                        else second_input_shape[-1]
                    )

                    if should_inline and "MatMul" in OPERATOR_VARIANTS:
                        variant_suffix, inline_template = self._get_variant("MatMul")
                        if inline_template:
                            inline_code = inline_template.format(
                                input1=first_input_var,
                                input2=second_input_var,
                                output=output_var,
                                M=M,
                                K=K,
                                N=N,
                            )
                            code = f"    {inline_marker} {variant_marker} // MatMul: M={M}, K={K}, N={N}\n    {inline_code}\n"
                        else:
                            code = f"    op_matmul{variant_suffix}({first_input_var}, {second_input_var}, {output_var}, {M}, {K}, {N});\n"
                    else:
                        code = f"    op_matmul{variant_suffix}({first_input_var}, {second_input_var}, {output_var}, {M}, {K}, {N});\n"
                elif len(first_input_shape) == 1 and len(second_input_shape) >= 2:
                    K = first_input_shape[0]
                    N = second_input_shape[-1]
                    if should_inline:
                        code = f"""    {inline_marker} // MatMul: vec @ mat (K={K}, N={N})
    for (int _j = 0; _j < {N}; _j++) {{ {output_var}[_j] = 0.0f; }}
    for (int _j = 0; _j < {N}; _j++) {{ for (int _k = 0; _k < {K}; _k++) {{ {output_var}[_j] += {first_input_var}[_k] * {second_input_var}[_k * {N} + _j]; }} }}
"""
                    else:
                        code = f"    op_matmul_vec_mat({first_input_var}, {second_input_var}, {output_var}, {K}, {N});\n"
                elif len(first_input_shape) >= 2 and len(second_input_shape) == 1:
                    M = first_input_shape[-2]
                    K = first_input_shape[-1]
                    if should_inline:
                        code = f"""    {inline_marker} // MatMul: mat @ vec (M={M}, K={K})
    for (int _i = 0; _i < {M}; _i++) {{ {output_var}[_i] = 0.0f; }}
    for (int _i = 0; _i < {M}; _i++) {{ for (int _k = 0; _k < {K}; _k++) {{ {output_var}[_i] += {first_input_var}[_i * {K} + _k] * {second_input_var}[_k]; }} }}
"""
                    else:
                        code = f"    op_matmul_mat_vec({first_input_var}, {second_input_var}, {output_var}, {M}, {K});\n"
                else:
                    # Generic fallback - simplified as element-wise multiply for inline
                    if should_inline:
                        code = f"    {inline_marker} // MatMul: generic (simplified)\n    for (int _i = 0; _i < {output_size}; _i++) {{ {output_var}[_i] = {first_input_var}[_i] * {second_input_var}[_i]; }}\n"
                    else:
                        code = f"    op_matmul_generic({first_input_var}, {second_input_var}, {output_var}, {output_size});\n"

        # Other unary operations with inline support
        elif op_name in ["LeakyReLU", "Round", "Floor", "Ceil", "Reciprocal", "Log2"]:
            if should_inline and op_name in OPERATOR_VARIANTS:
                _, op_template = self._get_variant(op_name)
                if op_template:
                    inline_code = op_template.format(
                        input=first_input_var, output=output_var, size=output_size
                    )
                    code = f"    {inline_marker} // {op_name}\n    {inline_code}\n"
                else:
                    if op_name == "LeakyReLU":
                        code = f"    op_leaky_relu({first_input_var}, {output_var}, {output_size}, 0.01f);\n"
                    else:
                        code = f"    op_{op_name.lower()}({first_input_var}, {output_var}, {output_size});\n"
            else:
                if op_name == "LeakyReLU":
                    code = f"    op_leaky_relu({first_input_var}, {output_var}, {output_size}, 0.01f);\n"
                else:
                    code = f"    op_{op_name.lower()}({first_input_var}, {output_var}, {output_size});\n"
        elif op_name in ["CastF32", "CastF64", "CastI32", "CastI64", "CastBool"]:
            cast_map = {
                "CastF32": "f32",
                "CastF64": "f64",
                "CastI32": "i32",
                "CastI64": "i64",
                "CastBool": "bool",
            }
            if should_inline and op_name in OPERATOR_VARIANTS:
                _, op_template = self._get_variant(op_name)
                if op_template:
                    inline_code = op_template.format(
                        input=first_input_var, output=output_var, size=output_size
                    )
                    code = f"    {inline_marker} // {op_name}\n    {inline_code}\n"
                else:
                    code = f"    op_cast_{cast_map[op_name]}({first_input_var}, {output_var}, {output_size});\n"
            else:
                code = f"    op_cast_{cast_map[op_name]}({first_input_var}, {output_var}, {output_size});\n"
        elif op_name in ["Min", "Max", "Greater", "Less", "Equal", "And", "Or", "Xor"]:
            if len(input_tensor_indices) >= 2:
                second_input_var = f"v_{input_tensor_indices[1]}"
                if should_inline and op_name in OPERATOR_VARIANTS:
                    _, op_template = self._get_variant(op_name)
                    if op_template:
                        inline_code = op_template.format(
                            input1=first_input_var,
                            input2=second_input_var,
                            output=output_var,
                            size=output_size,
                        )
                        code = f"    {inline_marker} // {op_name}\n    {inline_code}\n"
                    else:
                        code = f"    op_{op_name.lower()}({first_input_var}, {second_input_var}, {output_var}, {output_size});\n"
                else:
                    code = f"    op_{op_name.lower()}({first_input_var}, {second_input_var}, {output_var}, {output_size});\n"
        elif op_name == "Where":
            if len(input_tensor_indices) >= 3:
                second_input_var = f"v_{input_tensor_indices[1]}"
                third_input_var = f"v_{input_tensor_indices[2]}"
                if should_inline and op_name in OPERATOR_VARIANTS:
                    _, op_template = self._get_variant(op_name)
                    if op_template:
                        inline_code = op_template.format(
                            cond=first_input_var,
                            input1=second_input_var,
                            input2=third_input_var,
                            output=output_var,
                            size=output_size,
                        )
                        code = f"    {inline_marker} // Where\n    {inline_code}\n"
                    else:
                        code = f"    op_where({first_input_var}, {second_input_var}, {third_input_var}, {output_var}, {output_size});\n"
                else:
                    code = f"    op_where({first_input_var}, {second_input_var}, {third_input_var}, {output_var}, {output_size});\n"
        elif op_name == "Reshape":
            if should_inline and op_name in OPERATOR_VARIANTS:
                _, op_template = self._get_variant(op_name)
                if op_template:
                    inline_code = op_template.format(
                        input=first_input_var, output=output_var, size=output_size
                    )
                    code = f"    {inline_marker} // Reshape\n    {inline_code}\n"
                else:
                    code = f"    op_reshape({first_input_var}, {output_var}, {output_size});\n"
            else:
                code = (
                    f"    op_reshape({first_input_var}, {output_var}, {output_size});\n"
                )
        elif op_name == "Flatten":
            if should_inline and op_name in OPERATOR_VARIANTS:
                _, op_template = self._get_variant(op_name)
                if op_template:
                    inline_code = op_template.format(
                        input=first_input_var, output=output_var, size=output_size
                    )
                    code = f"    {inline_marker} // Flatten\n    {inline_code}\n"
                else:
                    code = f"    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
            else:
                code = f"    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
        elif op_name in [
            "Expand",
            "ExpandLast1",
            "ExpandLast2",
            "ExpandLast3",
            "ExpandLast4",
        ]:
            # Calculate input size from input shape
            first_input_shape = self.ir.vars[inst.iexpr.args[0]].shape
            input_size = (
                int(np.prod(first_input_shape)) if len(first_input_shape) > 0 else 1
            )
            if should_inline and "Expand" in OPERATOR_VARIANTS:
                _, op_template = self._get_variant("Expand")
                if op_template:
                    inline_code = op_template.format(
                        input=first_input_var,
                        output=output_var,
                        input_size=input_size,
                        output_size=output_size,
                    )
                    code = f"    {inline_marker} // {op_name}\n    {inline_code}\n"
                else:
                    code = f"    op_expand({first_input_var}, {output_var}, {input_size}, {output_size});\n"
            else:
                code = f"    op_expand({first_input_var}, {output_var}, {input_size}, {output_size});\n"
        elif op_name == "Squeeze":
            if should_inline and op_name in OPERATOR_VARIANTS:
                _, op_template = self._get_variant(op_name)
                if op_template:
                    inline_code = op_template.format(
                        input=first_input_var, output=output_var, size=output_size
                    )
                    code = f"    {inline_marker} // Squeeze\n    {inline_code}\n"
                else:
                    code = f"    op_squeeze({first_input_var}, {output_var}, {output_size});\n"
            else:
                code = (
                    f"    op_squeeze({first_input_var}, {output_var}, {output_size});\n"
                )
        elif op_name == "Unsqueeze":
            if should_inline and op_name in OPERATOR_VARIANTS:
                _, op_template = self._get_variant(op_name)
                if op_template:
                    inline_code = op_template.format(
                        input=first_input_var, output=output_var, size=output_size
                    )
                    code = f"    {inline_marker} // Unsqueeze\n    {inline_code}\n"
                else:
                    code = f"    op_unsqueeze({first_input_var}, {output_var}, {output_size});\n"
            else:
                code = f"    op_unsqueeze({first_input_var}, {output_var}, {output_size});\n"
        elif op_name == "Transpose":
            # Simplified transpose - just copy for now (full impl would need permutation logic)
            if should_inline:
                code = f"    {inline_marker} // Transpose\n    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
            else:
                code = f"    op_transpose({first_input_var}, {output_var}, (int[]){{1, 1, 1, 1}}, (int[]){{0, 1, 2, 3}}, {len(output_shape)});\n"
        elif op_name == "Slice":
            # Simplified slice - just copy for now
            if should_inline:
                code = f"    {inline_marker} // Slice\n    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
            else:
                code = f"    op_slice({first_input_var}, {output_var}, (int[]){{1, 1}}, (int[]){{1, 1}}, (int[]){{0, 0}}, {len(output_shape)});\n"
        elif op_name in ["ConstPad", "ReplicatePad", "ReflectPad"]:
            first_input_shape = self.ir.vars[inst.iexpr.args[0]].shape
            input_size = (
                int(np.prod(first_input_shape)) if len(first_input_shape) > 0 else 1
            )
            if should_inline and op_name in OPERATOR_VARIANTS:
                _, op_template = self._get_variant(op_name)
                if op_template:
                    inline_code = op_template.format(
                        input=first_input_var,
                        output=output_var,
                        input_size=input_size,
                        output_size=output_size,
                    )
                    code = f"    {inline_marker} // {op_name}\n    {inline_code}\n"
                else:
                    if op_name == "ConstPad":
                        code = f"    op_const_pad({first_input_var}, {output_var}, {input_size}, {output_size}, 0.0f);\n"
                    elif op_name == "ReplicatePad":
                        code = f"    op_replicate_pad({first_input_var}, {output_var}, {input_size}, {output_size});\n"
                    else:
                        code = f"    op_reflect_pad({first_input_var}, {output_var}, {input_size}, {output_size}, (int[]){{1, 1}});\n"
            else:
                if op_name == "ConstPad":
                    code = f"    op_const_pad({first_input_var}, {output_var}, {input_size}, {output_size}, 0.0f);\n"
                elif op_name == "ReplicatePad":
                    code = f"    op_replicate_pad({first_input_var}, {output_var}, {input_size}, {output_size});\n"
                else:
                    code = f"    op_reflect_pad({first_input_var}, {output_var}, {input_size}, {output_size}, (int[]){{1, 1}});\n"
        elif op_name in ["Triu", "Tril"]:
            if len(output_shape) >= 2:
                rows, cols = output_shape[0], output_shape[1]
                if should_inline and op_name in OPERATOR_VARIANTS:
                    _, op_template = self._get_variant(op_name)
                    if op_template:
                        inline_code = op_template.format(
                            input=first_input_var,
                            output=output_var,
                            rows=rows,
                            cols=cols,
                        )
                        code = f"    {inline_marker} // {op_name}\n    {inline_code}\n"
                    else:
                        code = f"    op_{op_name.lower()}({first_input_var}, {output_var}, {rows}, {cols});\n"
                else:
                    code = f"    op_{op_name.lower()}({first_input_var}, {output_var}, {rows}, {cols});\n"
            else:
                if should_inline:
                    code = f"    {inline_marker} // {op_name}\n    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
                else:
                    code = f"    op_reshape({first_input_var}, {output_var}, {output_size});\n"
        elif op_name == "Constant":
            if should_inline and op_name in OPERATOR_VARIANTS:
                _, op_template = self._get_variant(op_name)
                if op_template:
                    inline_code = op_template.format(
                        output=output_var, size=output_size
                    )
                    code = f"    {inline_marker} // Constant\n    {inline_code}\n"
                else:
                    code = f"    op_constant({output_var}, {output_size}, 0.0f);\n"
            else:
                code = f"    op_constant({output_var}, {output_size}, 0.0f);\n"
        elif op_name in [
            "TorchReduceSum",
            "ReduceSum",
            "ReduceMin",
            "ReduceMax",
            "ReduceMean",
            "ReduceProd",
            "ArgMin",
            "ArgMax",
        ]:
            # Get input size for reduction
            first_input_shape = self.ir.vars[inst.iexpr.args[0]].shape
            input_size = int(np.prod(first_input_shape))
            if should_inline and op_name in OPERATOR_VARIANTS:
                _, op_template = self._get_variant(op_name)
                if op_template:
                    inline_code = op_template.format(
                        input=first_input_var, output=output_var, input_size=input_size
                    )
                    code = f"    {inline_marker} // {op_name}\n    {inline_code}\n"
                else:
                    code = self._get_reduction_fallback(
                        op_name, first_input_var, output_var, input_size
                    )
            else:
                code = self._get_reduction_fallback(
                    op_name, first_input_var, output_var, input_size
                )
        elif op_name == "Clip":
            if should_inline and op_name in OPERATOR_VARIANTS:
                _, op_template = self._get_variant(op_name)
                if op_template:
                    inline_code = op_template.format(
                        input=first_input_var,
                        output=output_var,
                        size=output_size,
                        min_val="0.0f",
                        max_val="1.0f",
                    )
                    code = f"    {inline_marker} // Clip\n    {inline_code}\n"
                else:
                    code = f"    op_clip({first_input_var}, {output_var}, {output_size}, 0.0f, 1.0f);\n"
            else:
                code = f"    op_clip({first_input_var}, {output_var}, {output_size}, 0.0f, 1.0f);\n"
        elif op_name in [
            "NearestInterp",
            "LinearInterp",
            "BilinearInterp",
            "BicubicInterp",
            "TrilinearInterp",
        ]:
            # Interpolation - simplified as memcpy (actual impl would do proper scaling)
            if should_inline:
                code = f"    {inline_marker} // {op_name}\n    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
            else:
                interp_map = {
                    "NearestInterp": "nearest",
                    "LinearInterp": "linear",
                    "BilinearInterp": "bilinear",
                    "BicubicInterp": "bicubic",
                    "TrilinearInterp": "trilinear",
                }
                code = f"    op_{interp_map[op_name]}_interp({first_input_var}, {output_var}, {output_size}, {output_size});\n"
        elif op_name.startswith("Concat"):
            # For concat, inline as memcpy when there's only one input (simplified)
            if should_inline:
                code = f"    {inline_marker} // {op_name}\n    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
            else:
                code = f"    op_concat1((const float*[]){{{first_input_var}}}, {output_var}, (int[]){{{output_size}}}, 1);\n"
        elif op_name in ["MaxPool2d", "AvgPool2d"]:
            # Pooling - simplified as memcpy for inline
            if should_inline:
                code = f"    {inline_marker} // {op_name}\n    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
            else:
                if op_name == "MaxPool2d":
                    code = f"    op_maxpool2d({first_input_var}, {output_var}, 1, {output_shape[1] if len(output_shape) > 1 else 1}, {output_shape[2] if len(output_shape) > 2 else 1}, {output_shape[3] if len(output_shape) > 3 else 1}, 2, 2, 2, 2, 0, 0);\n"
                else:
                    code = f"    op_avgpool2d({first_input_var}, {output_var}, 1, {output_shape[1] if len(output_shape) > 1 else 1}, {output_shape[2] if len(output_shape) > 2 else 1}, {output_shape[3] if len(output_shape) > 3 else 1}, 2, 2, 2, 2, 0, 0);\n"
        elif op_name == "BatchNorm2d":
            if should_inline:
                code = f"    {inline_marker} // BatchNorm2d\n    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
            else:
                code = f"    op_batchnorm2d({first_input_var}, NULL, NULL, NULL, NULL, {output_var}, {output_size});\n"
        elif op_name in ["NCHWConv2d", "Conv1d", "Conv2d"]:
            # Convolution - simplified as memcpy for inline
            if should_inline:
                code = f"    {inline_marker} // {op_name}\n    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
            else:
                if op_name == "NCHWConv2d":
                    code = f"    op_nchw_conv2d({first_input_var}, NULL, NULL, {output_var}, 1, 3, 3, {output_shape[2] if len(output_shape) > 2 else 1}, {output_shape[3] if len(output_shape) > 3 else 1}, 3, 3, 1, 1, 0, 0);\n"
                elif op_name == "Conv1d":
                    code = f"    op_conv1d({first_input_var}, NULL, NULL, {output_var}, 1, 3, 3, {output_shape[1] if len(output_shape) > 1 else 1}, 3, 1, 0);\n"
                else:
                    code = f"    op_conv2d({first_input_var}, NULL, NULL, {output_var}, 1, {output_shape[2] if len(output_shape) > 2 else 1}, {output_shape[3] if len(output_shape) > 3 else 1}, 3, 3, 3, 1, 1, 0, 0);\n"
        elif op_name == "Linear":
            if should_inline:
                code = f"    {inline_marker} // Linear\n    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
            else:
                first_input_shape = self.ir.vars[inst.iexpr.args[0]].shape
                if hasattr(inst.iexpr.op, "ifeat") and hasattr(inst.iexpr.op, "ofeat"):
                    ifeat = inst.iexpr.op.ifeat
                    ofeat = inst.iexpr.op.ofeat
                    code = f"    op_linear({first_input_var}, {output_var}, {ifeat}, {ofeat}, {output_size});\n"
                else:
                    code = f"    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
        elif op_name == "PReLU":
            if len(input_tensor_indices) >= 2:
                second_input_var = f"v_{input_tensor_indices[1]}"
                if should_inline:
                    code = f"    {inline_marker} // PReLU\n    for (int _i = 0; _i < {output_size}; _i++) {{ {output_var}[_i] = ({first_input_var}[_i] >= 0.0f) ? {first_input_var}[_i] : {second_input_var}[_i] * {first_input_var}[_i]; }}\n"
                else:
                    code = f"    op_prelu({first_input_var}, {second_input_var}, {output_var}, {output_size});\n"
            else:
                if should_inline:
                    code = f"    {inline_marker} // PReLU (fallback to LeakyReLU)\n    for (int _i = 0; _i < {output_size}; _i++) {{ {output_var}[_i] = ({first_input_var}[_i] >= 0.0f) ? {first_input_var}[_i] : 0.01f * {first_input_var}[_i]; }}\n"
                else:
                    code = f"    op_leaky_relu({first_input_var}, {output_var}, {output_size}, 0.01f);\n"
        else:
            # Fallback
            if len(input_tensor_indices) > 0 and input_tensor_indices[0] >= 0:
                code = f"    // Unsupported operation: {op_name}, copying input to {output_var}\n"
                code += f"    memcpy({output_var}, {first_input_var}, {output_size} * sizeof(float));\n"
            else:
                code = f"    // Unsupported operation: {op_name}, initializing {output_var} with zeros\n"
                code += f"    for (int i = 0; i < {output_size}; i++) {{ {output_var}[i] = 0.0f; }}\n"

        return code

    def _get_reduction_fallback(
        self, op_name: str, input_var: str, output_var: str, input_size: int
    ) -> str:
        """Get fallback code for reduction operations."""
        if op_name in ["TorchReduceSum", "ReduceSum"]:
            return f"    {output_var}[0] = op_sum({input_var}, {input_size});\n"
        elif op_name == "ReduceMin":
            return f"    {output_var}[0] = op_reducemin({input_var}, {input_size});\n"
        elif op_name == "ReduceMax":
            return f"    {output_var}[0] = op_reducemax({input_var}, {input_size});\n"
        elif op_name == "ReduceMean":
            return f"    {output_var}[0] = op_mean({input_var}, {input_size});\n"
        elif op_name == "ReduceProd":
            return f"    {output_var}[0] = op_reduceprod({input_var}, {input_size});\n"
        elif op_name == "ArgMin":
            return (
                f"    {output_var}[0] = (float)op_argmin({input_var}, {input_size});\n"
            )
        elif op_name == "ArgMax":
            return (
                f"    {output_var}[0] = (float)op_argmax({input_var}, {input_size});\n"
            )
        else:
            return f"    {output_var}[0] = 0.0f; // Unknown reduction\n"

    def _emit_weight_initialization(
        self, mod_name: str, path: Optional[os.PathLike] = None
    ) -> str:
        """Generate C code to initialize model weights."""
        weight_code = []

        weight_code.append(
            f"""
// Weight initialization for {mod_name}
void initialize_{mod_name}_weights() {{
    // In practice, this would load weights from a file or initialize them
    // Example weight initialization
    // float conv_weight_data[] = {{...}};
    // float conv_bias_data[] = {{...}};
    // Load weights into the model
    // This would be specific to your model architecture
}}
"""
        )

        return "\n".join(weight_code)

    def _emit_input_initialization(
        self, inp_name: str, path: Optional[os.PathLike] = None
    ) -> str:
        """Generate C code to initialize input tensors."""
        input_code = []

        input_code.append(
            f"""
// Input initialization for testing
void initialize_test_inputs(float** input_data, const int** input_shapes, int* input_ndims) {{

    // Static shape arrays (could be made dynamic)
"""
        )

        # Generate static shape arrays
        shape_arrays = []
        for i, (name, tensor_spec) in enumerate(self.input_like.items()):
            shape_str = ", ".join(map(str, tensor_spec.shape))
            shape_arrays.append(f"    static int input_shape_{i}[] = {{{shape_str}}};")

        input_code.extend(shape_arrays)
        input_code.append("\n")

        # Initialize inputs
        for i, (name, tensor_spec) in enumerate(self.input_like.items()):
            shape_str = "x".join(map(str, tensor_spec.shape))
            size = int(np.prod(tensor_spec.shape))

            input_code.append(
                f"""
    // Input {i}: {name} (shape: {shape_str})
    input_shapes[{i}] = input_shape_{i};
    input_ndims[{i}] = {len(tensor_spec.shape)};
    input_data[{i}] = (float*)malloc({size} * sizeof(float));

    // Initialize with random values or test data
    for (int j = 0; j < {size}; j++) {{
        input_data[{i}][j] = (float)rand() / RAND_MAX;  // Random [0, 1]
    }}
"""
            )

        input_code.append(
            """
}
"""
        )

        return "\n".join(input_code)
