#include <ATen/ATen.h>
#include <ATen/autocast_mode.h>

#include <cstdio>
#include <vector>

namespace {

constexpr auto cuda = at::kCUDA;

int autocast_state() {
  return (static_cast<int>(at::autocast::get_autocast_dtype(cuda)) << 1) |
      at::autocast::is_autocast_enabled(cuda);
}

void set_autocast(int state) {
  at::autocast::set_autocast_dtype(cuda, static_cast<at::ScalarType>(state >> 1));
  at::autocast::set_autocast_enabled(cuda, (state & 1) != 0);
}

std::vector<at::Tensor> tensor_list(at::Tensor* const* tensors, size_t count) {
  std::vector<at::Tensor> list;
  list.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    list.push_back(*tensors[i]);
  }
  return list;
}

void report(const char* what, char* error, size_t error_length) {
  std::snprintf(error, error_length, "%s", what);
}

} // namespace

extern "C" int nvc_enter_autocast(int precision) {
  int previous = autocast_state();
  at::autocast::increment_nesting();
  at::autocast::set_autocast_enabled(cuda, precision != 0);
  if (precision != 0) {
    at::autocast::set_autocast_dtype(cuda, precision == 2 ? at::kBFloat16 : at::kHalf);
  }
  return previous;
}

extern "C" void nvc_leave_autocast(int previous) {
  if (at::autocast::decrement_nesting() == 0) {
    at::autocast::clear_cache();
  }
  set_autocast(previous);
}

// One multi-tensor AdamW update (torch.optim.AdamW(fused=True) semantics).
// All lists hold `count` tensors on one device with one floating dtype.
// The per-parameter step counters are incremented here, as in PyTorch.
extern "C" int nvc_fused_adamw(
    at::Tensor* const* params, at::Tensor* const* grads, at::Tensor* const* exp_avgs,
    at::Tensor* const* exp_avg_sqs, at::Tensor* const* steps, size_t count, double lr,
    double beta1, double beta2, double weight_decay, double eps, char* error,
    size_t error_length) {
  try {
    at::AutoGradMode no_grad(false);
    auto p = tensor_list(params, count);
    auto g = tensor_list(grads, count);
    auto m = tensor_list(exp_avgs, count);
    auto v = tensor_list(exp_avg_sqs, count);
    auto s = tensor_list(steps, count);
    at::_foreach_add_(s, 1);
    at::_fused_adamw_(p, g, m, v, {}, s, lr, beta1, beta2, weight_decay, eps, false, false);
    return 1;
  } catch (const c10::Error& exception) {
    report(exception.what_without_backtrace(), error, error_length);
  } catch (const std::exception& exception) {
    report(exception.what(), error, error_length);
  }
  return 0;
}

// self[i] += weight * (end[i] - self[i]) for every tensor, as one multi-tensor kernel.
extern "C" int nvc_foreach_lerp(
    at::Tensor* const* self, at::Tensor* const* end, size_t count, double weight, char* error,
    size_t error_length) {
  try {
    at::AutoGradMode no_grad(false);
    auto a = tensor_list(self, count);
    auto b = tensor_list(end, count);
    at::_foreach_lerp_(a, b, weight);
    return 1;
  } catch (const c10::Error& exception) {
    report(exception.what_without_backtrace(), error, error_length);
  } catch (const std::exception& exception) {
    report(exception.what(), error, error_length);
  }
  return 0;
}
