import torch
import torch.nn as nn

# Hook site: where in the residual stream we read/write.
# - "layer_output": residual stream *after* the full layer (attn + residual + MLP + residual).
#   This is what the next layer actually sees; steering here is mechanistically correct.
# - "o_proj": output of self_attn.o_proj only (before adding to residual, before MLP).
#   One step "behind" the true layer output; legacy option.
HOOK_LAYER_OUTPUT = "layer_output"
HOOK_O_PROJ = "o_proj"


class LlavaSteeringWrapper:
    """
    Hook into LLaVA's decoder layers for (1) extracting activations and (2) injecting
    steering vectors. By default hooks at layer_output (residual stream after the
    full layer) so steering is applied to the representation the next layer sees;
    o_proj is one step behind that and can be used via hook_at="o_proj" for legacy.
    """
    def __init__(self, model, tokenizer, layer_idx=16, hook_at="layer_output"):
        self.model = model
        self.tokenizer = tokenizer
        self.layer_idx = layer_idx
        self.device = model.device
        self.hook_at = hook_at if hook_at in (HOOK_LAYER_OUTPUT, HOOK_O_PROJ) else HOOK_LAYER_OUTPUT

        self.hook_handle = None
        self.captured_activations = None
        self.steering_vector = None
        self.coeff = 1.0

    def _hook_fn(self, module, input, output):
        if isinstance(output, tuple):
            hidden_states = output[0]
        else:
            hidden_states = output

        if self.steering_vector is not None:
            steering_tensor = self.steering_vector.to(hidden_states.device, dtype=hidden_states.dtype)
            hidden_states = hidden_states + (self.coeff * steering_tensor)
            if isinstance(output, tuple):
                return (hidden_states,) + output[1:]
            return hidden_states

        self.captured_activations = hidden_states.detach().cpu()
        return output

    def register(self):
        if self.hook_handle is not None:
            return

        target_layer = self.model.model.layers[self.layer_idx]
        if self.hook_at == HOOK_O_PROJ:
            self.hook_handle = target_layer.self_attn.o_proj.register_forward_hook(self._hook_fn)
            print(f"Hook registered at Layer {self.layer_idx} (self_attn.o_proj)")
        else:
            self.hook_handle = target_layer.register_forward_hook(self._hook_fn)
            print(f"Hook registered at Layer {self.layer_idx} (layer_output / residual stream)")

    def remove(self):
        """Removes the hook to return model to normal."""
        if self.hook_handle:
            self.hook_handle.remove()
            self.hook_handle = None
            print("Hook removed.")

    def set_steering_vector(self, vector, coeff=1.0):
        """Enables Steering Mode."""
        self.steering_vector = vector
        self.coeff = coeff

    def clear_steering_vector(self):
        """Disables Steering Mode (returns to Recording Mode or Normal)."""
        self.steering_vector = None

    def get_last_token_activation(self):
        """Helper to retrieve the last token's state from the most recent pass."""
        if self.captured_activations is not None:
            return self.captured_activations[:, -1, :] # [Batch, Hidden_Dim]
        return None