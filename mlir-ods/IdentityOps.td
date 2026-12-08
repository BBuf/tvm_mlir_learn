include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Learn_Dialect : Dialect {
  let name = "learn";
  let cppNamespace = "::learn";
}

def Learn_IdentityOp : Op<Learn_Dialect, "identity", [Pure, SameOperandsAndResultType]> {
  let summary = "Return the input unchanged";
  let arguments = (ins AnyType:$input);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
}
