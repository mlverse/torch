#define LANTERN_BUILD
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/script.h>  // One-stop header.
#include <torch/torch.h>

#include <unordered_set>

#include "lantern/lantern.h"
#include "utils.hpp"

using namespace torch::jit::tracer;
using namespace torch::jit;

void* _lantern_CompilationUnit_new() {
  LANTERN_FUNCTION_START;
  auto cu = torch::jit::CompilationUnit();
  return make_raw::CompilationUnit(cu);
  LANTERN_FUNCTION_END;
}

void* _lantern_create_traceable_fun(void* (*r_caller)(void*, void*), void* fn) {
  LANTERN_FUNCTION_START;
  std::function<Stack(Stack)> tr_fn = [r_caller, fn](Stack x) {
    // auto r_fn = *reinterpret_cast<std::function<void*(void*)>*>(fn);
    auto tmp = Stack(x);
    void* out = (*r_caller)((void*)(&tmp), fn);
    // if the R function call fails itt will return nullptr by convention.
    if (out == nullptr)
      throw std::runtime_error("Error in the R function execution.");

    return *reinterpret_cast<Stack*>(out);
  };

  return (void*)new std::function<Stack(Stack)>(tr_fn);
  LANTERN_FUNCTION_END;
}

// TorchScript writes methods as Python source. It cannot parse R names like
// x.y and can silently rename e.g. class to class0, shadowing another input.
static std::string method_input_name(const std::string& name, size_t pos = 0) {
  // Give unnamed ... inputs distinct names that R callers cannot match.
  if (name.empty()) return "__r_pos_" + std::to_string(pos);

  static const std::unordered_set<std::string> reserved = {
      "False",     "None",     "True",      "and",    "as",       "assert",
      "async",     "await",    "break",     "class",  "continue", "def",
      "del",       "elif",     "else",      "except", "finally",  "for",
      "from",      "global",   "if",        "import", "in",       "is",
      "lambda",    "nonlocal", "not",       "or",     "pass",     "raise",
      "return",    "try",      "while",     "with",   "yield",    "self",
      "CONSTANTS", "ops",      "__torch__", "torch",  "Ellipsis", "NoneType",
      "_"};
  constexpr auto identifier_chars =
      "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
  if (!name.starts_with("__r_") && !reserved.contains(name) &&
      name.find_first_of("0123456789") != 0 &&
      name.find_first_not_of(identifier_chars) == std::string::npos)
    return name;

  // Escape the prefix itself as well so distinct names stay distinct.
  std::string escaped = "__r";
  for (unsigned char c : name) escaped += "_" + std::to_string(c);
  return escaped;
}

void* _lantern_trace_fn_with_names(void* fn, void* inputs,
                                   void* compilation_unit, bool strict,
                                   void* module, void* name, bool should_mangle,
                                   bool qualified_name, void* argument_names) {
  LANTERN_FUNCTION_START;
  std::function<Stack(Stack)> fn_ =
      *reinterpret_cast<std::function<Stack(Stack)>*>(fn);
  Stack inputs_ = *reinterpret_cast<Stack*>(inputs);
  auto module_ = reinterpret_cast<torch::jit::script::Module*>(module);
  auto name_ = from_raw::string(name);

  std::function<std::string(const torch::autograd::Variable&)> var_fn =
      [](const torch::autograd::Variable& x) { return ""; };

  const auto& keys = from_raw::vector::string(argument_names);
  auto names = keys;
  for (size_t i = 0; i < names.size(); ++i)
    names[i] = method_input_name(keys[i], i);
  auto traced = torch::jit::tracer::trace(inputs_, fn_, var_fn, strict, false,
                                          module_, names);

  const auto name2 = qualified_name
    ? QualifiedName(*module_->type()->name(), name_)
    : name_;

  auto tr_fn =
      from_raw::CompilationUnit(compilation_unit)
          .create_function(name2, std::get<0>(traced)->graph, should_mangle);

  // Standalone functions can use the original names in their call schema.
  if (!module_) {
    const auto& schema = tr_fn->getSchema();
    auto args = schema.arguments();
    for (size_t i = 0; i < args.size(); ++i)
      args[i] = c10::Argument(keys[i], args[i].type());
    tr_fn->setSchema(schema.cloneWithArguments(std::move(args)));
  }

  return (void*)tr_fn;
  LANTERN_FUNCTION_END;
}

void* _lantern_call_traced_fn(void* fn, void* inputs) {
  LANTERN_FUNCTION_START
  auto fn_ = reinterpret_cast<GraphFunction*>(fn);
  Stack inputs_ = *reinterpret_cast<Stack*>(inputs);

  auto outputs = torch::jit::Stack();
  auto out = (*fn_)(inputs_);
  outputs.push_back(out);

  return make_ptr<torch::jit::Stack>(outputs);
  LANTERN_FUNCTION_END
}

void* _lantern_jit_call_named(void* fn, void* inputs, void* names,
                              bool is_method) {
  LANTERN_FUNCTION_START
  auto* method = is_method ? static_cast<Method*>(fn) : nullptr;
  auto& function = method ? method->function() : *static_cast<Function*>(fn);
  const auto& schema = function.getSchema();
  const auto& values = *static_cast<Stack*>(inputs);
  const auto& keys = from_raw::vector::string(names);

  // R matches names first, then fills the remaining slots in order. A
  // method's first argument (self) is already bound by TorchScript.
  Kwargs kwargs;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (keys[i].empty()) continue;
    const auto key = is_method ? method_input_name(keys[i]) : keys[i];
    auto index = schema.argumentIndexWithName(key);
    if (!index || (is_method && *index == 0))
      throw std::invalid_argument("Unknown argument '" + keys[i] + "'.");
    if (!kwargs.emplace(key, values[i]).second)
      throw std::invalid_argument("Duplicate argument '" + keys[i] + "'.");
  }

  const auto& args = schema.arguments();
  Stack positional;
  size_t pos = is_method ? 1 : 0;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (!keys[i].empty()) continue;
    // TorchScript needs a contiguous positional prefix before any keywords.
    while (pos < args.size()) {
      auto named = kwargs.extract(args[pos].name());
      if (!named) break;
      positional.push_back(std::move(named.mapped()));
      ++pos;
    }
    if (pos == args.size()) throw std::invalid_argument("Too many arguments.");
    positional.push_back(values[i]);
    ++pos;
  }

  auto out = method ? (*method)(std::move(positional), kwargs)
                    : function(std::move(positional), kwargs);
  return make_ptr<Stack>(Stack{out});
  LANTERN_FUNCTION_END
}

void addFunctionToModule(Module& module, const GraphFunction* func) {
  LANTERN_FUNCTION_START
  // Make a graph with a fake self argument
  auto graph = func->graph()->copy();
  const auto& args = func->getSchema().arguments();
  for (size_t i = 0; i < args.size(); ++i)
    graph->inputs()[i]->setDebugName(method_input_name(args[i].name(), i));
  auto v = graph->insertInput(0, "self");
  v->setType(module._ivalue()->type());
  const auto name = QualifiedName(*module.type()->name(), "forward");
  auto method =
      module._ivalue()->compilation_unit()->create_function(name, graph);
  module.type()->addMethod(method);
  LANTERN_FUNCTION_END_VOID
}

void _lantern_traced_fn_save(void* fn, const char* filename) {
  LANTERN_FUNCTION_START;
  auto fn_ = reinterpret_cast<GraphFunction*>(fn);
  auto filename_ = std::string(filename);

  Module module("__torch__.PlaceholderModule");

  module.register_attribute("training", BoolType::get(), true);
  addFunctionToModule(module, fn_);
  module.save(filename_);
  LANTERN_FUNCTION_END_VOID;
}

const char* _lantern_traced_fn_graph_print(void* fn) {
  LANTERN_FUNCTION_START
  auto fn_ = reinterpret_cast<GraphFunction*>(fn);
  std::string str = fn_->graph()->toString();
  char* cstr = new char[str.length() + 1];
  strcpy(cstr, str.c_str());
  return cstr;
  LANTERN_FUNCTION_END
}

void* _lantern_jit_load(const char* path) {
  LANTERN_FUNCTION_START
  auto module = new torch::jit::script::Module();
  *module = torch::jit::load(std::string(path));
  return (void*)module;
  LANTERN_FUNCTION_END
}

void* _lantern_call_jit_script(void* module, void* inputs) {
  LANTERN_FUNCTION_START
  Stack inputs_ = *reinterpret_cast<Stack*>(inputs);
  auto module_ = reinterpret_cast<torch::jit::script::Module*>(module);

  auto outputs = torch::jit::Stack();
  auto out = module_->forward(inputs_);
  outputs.push_back(out);

  return make_ptr<torch::jit::Stack>(outputs);
  LANTERN_FUNCTION_END
}

void _trace_r_nn_module() {
  LANTERN_FUNCTION_START;
  auto x = torch::randn({10, 10});

  torch::jit::Stack inputs;
  inputs.push_back(x);

  std::function<torch::jit::Stack(torch::jit::Stack)> fn =
      [](torch::jit::Stack x) {
        auto res = torch::relu(x[0].toTensor());
        res = torch::exp(res);
        torch::jit::Stack output;
        output.push_back(res);
        return output;
      };

  std::function<std::string(const torch::autograd::Variable&)> var_fn =
      [](const torch::autograd::Variable& x) { return ""; };

  auto traced = torch::jit::tracer::trace(inputs, fn, var_fn);

  auto cu = torch::jit::CompilationUnit();
  auto z = cu.create_function("name", std::get<0>(traced)->graph, true);

  std::cout << "calling JIT" << std::endl;

  auto t = std::get<0>(traced);
  std::cout << t->graph->toString() << std::endl;
  auto node = t->graph->param_node();
  std::cout << node->attributeNames() << std::endl;

  std::cout << "calling JIT" << std::endl;
  std::cout << (*z)(inputs).toTensor() << std::endl;
  LANTERN_FUNCTION_END_VOID;
}

void _lantern_traced_fn_save_for_mobile(void* fn, const char* filename) {
  LANTERN_FUNCTION_START;
  auto fn_ = reinterpret_cast<GraphFunction*>(fn);
  auto filename_ = std::string(filename);

  Module module("__torch__.PlaceholderModule");

  module.register_attribute("training", BoolType::get(), true);
  addFunctionToModule(module, fn_);
  module._save_for_mobile(filename_);
  LANTERN_FUNCTION_END_VOID;
}
