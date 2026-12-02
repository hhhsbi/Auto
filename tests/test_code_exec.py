"""
test_code_exec.py —— 代码执行器安全加固测试

覆盖：
  1) 代码块围栏剥离
  2) AST 白名单拒绝危险导入/名称/属性/外部路径
  3) 沙箱环境不继承业务密钥
  4) 安全代码可正常执行（保持原有代码分析/绘图能力）
"""
import pytest

from main import (
    _strip_code_fences,
    _validate_generated_code,
    _sandbox_env,
    _docker_command,
    execute_python_code,
    ENABLE_CODE_EXEC,
    CODE_EXEC_IMAGE,
)


class TestFenceStrip:
    def test_plain_code(self):
        assert _strip_code_fences("print(1)") == "print(1)"

    def test_python_fence(self):
        assert _strip_code_fences("```python\nprint(1)\n```") == "print(1)"

    def test_unclosed_fence(self):
        assert _strip_code_fences("```python\nprint(1)") == "print(1)"


class TestValidation:
    @pytest.mark.parametrize("code", [
        "import os\nprint(os.getenv('JWT_SECRET'))",
        "import sys",
        "import subprocess",
        "from os import environ",
        "open('C:/Windows/win.ini').read()",
        "print(__import__('os').getenv('JWT_SECRET'))",
        "pd.read_csv('D:/secret.csv')",
        "import pandas as pd\npd.read_csv('https://example.com/a.csv')",
        "print((1).__class__.__mro__)",
    ])
    def test_rejects_dangerous(self, code):
        assert _validate_generated_code(code) is not None

    @pytest.mark.parametrize("code", [
        "print(1 + 1)",
        "import pandas as pd\nprint(pd.DataFrame({'a': [1, 2]}).shape)",
        "import matplotlib.pyplot as plt\nplt.savefig('chart.png')",
        "from statistics import mean\nprint(mean([1, 2, 3]))",
    ])
    def test_accepts_analysis_code(self, code):
        assert _validate_generated_code(code) is None


class TestSandboxEnv:
    def test_no_business_secrets(self, tmp_path):
        env = _sandbox_env(tmp_path)
        assert "DEEPSEEK_API_KEY" not in env
        assert "JWT_SECRET" not in env
        assert "LANGCHAIN_API_KEY" not in env
        assert env["MPLBACKEND"] == "Agg"


class TestDockerCommand:
    def test_docker_is_network_isolated_and_readonly(self, tmp_path):
        cmd = _docker_command(tmp_path, "autoresearch-test")
        joined = " ".join(cmd)
        assert "--network none" in joined
        assert "--read-only" in joined
        assert "--cap-drop ALL" in joined
        assert "no-new-privileges" in joined
        assert f"{tmp_path}:/work:rw" in joined
        assert CODE_EXEC_IMAGE in cmd
        assert cmd[-3:] == ["python", "-I", "-B"] or cmd[-4:] == ["python", "-I", "-B", "script.py"]


@pytest.mark.skipif(not ENABLE_CODE_EXEC, reason="代码执行被环境变量关闭")
class TestExecution:
    def test_execute_safe_code(self):
        result = execute_python_code("print(1 + 1)", timeout_sec=10)
        assert result["success"] is True
        assert "2" in result["stdout"]

    def test_dangerous_code_is_blocked(self):
        result = execute_python_code("import os\nprint(os.getcwd())", timeout_sec=5)
        assert result["success"] is False
        assert "安全校验拒绝执行" in result["stderr"]

    def test_write_outside_workdir_is_blocked(self):
        code = (
            "import pandas as pd\n"
            'p = pd.io.common.os.path.join(pd.io.common.os.path.abspath("/"), '
            '"autoresearch_should_not_exist.csv")\n'
            'pd.DataFrame({"a": [1]}).to_csv(p)\n'
        )
        result = execute_python_code(code, timeout_sec=20)
        assert result["success"] is False
        assert "沙箱拒绝" in result["stderr"] or "PermissionError" in result["stderr"]

    def test_network_is_blocked(self):
        code = (
            "import pandas as pd\n"
            'u = "ht" + "tp://127.0.0.1:1/never.csv"\n'
            "pd.read_csv(u)\n"
        )
        result = execute_python_code(code, timeout_sec=20)
        assert result["success"] is False
