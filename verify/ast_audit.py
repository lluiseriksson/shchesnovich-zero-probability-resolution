import ast
import sys

FORBIDDEN_IMPORTS = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal", "torch", "jax"}
FORBIDDEN_CALLS = {"float", "complex"}


def audit_file(path):
    src = open(path, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=path)
    float_lits = 0
    bad_calls = 0
    bad_imports = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            float_lits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                bad_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                bad_imports += 1
    print(f"AST_AUDIT({path}) = ({float_lits}, {bad_calls}, {bad_imports})")
    assert (float_lits, bad_calls, bad_imports) == (0, 0, 0), "AST audit failed!"


if __name__ == "__main__":
    audit_file(sys.argv[1] if len(sys.argv) > 1 else "verify/verify_zero_float.py")