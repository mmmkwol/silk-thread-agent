"""API配置管理器 - 管理多个LLM API的增删改查、测试连接、JSON持久化

安全提醒：api_configs.json 中 API Key 以明文存储，切勿提交到公开仓库
（已在 .gitignore 中排除）。如需更高安全性，请改用环境变量或密钥管理服务。
"""

import json
import os
import sys
import urllib.request
import urllib.error


class ApiConfigManager:
    """管理api_configs.json中的多API配置"""

    CONFIG_FILE = "api_configs.json"

    def __init__(self, config_file=None):
        if config_file:
            self.CONFIG_FILE = config_file
        self.configs = self._load()
        self._warn_if_unprotected()

    def _warn_if_unprotected(self):
        """启动时检测 .gitignore 是否排除了配置文件，提醒用户安全风险"""
        gitignore_path = ".gitignore"
        protected = False
        if os.path.exists(gitignore_path):
            with open(gitignore_path, "r", encoding="utf-8") as f:
                for line in f:
                    if self.CONFIG_FILE in line:
                        protected = True
                        break
        if not protected:
            print(
                f"[安全警告] {self.CONFIG_FILE} 包含明文 API Key，"
                f"但未被 .gitignore 排除，请勿提交到公开仓库！",
                file=sys.stderr,
            )

    def _load(self):
        if os.path.exists(self.CONFIG_FILE):
            try:
                with open(self.CONFIG_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
            except Exception:
                pass
        return []

    def save(self):
        with open(self.CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(self.configs, f, ensure_ascii=False, indent=2)
        # 确保文件权限仅限当前用户（Unix系生效，Windows为最佳努力）
        try:
            os.chmod(self.CONFIG_FILE, 0o600)
        except Exception:
            pass

    def add(self, config: dict):
        """添加一个API配置"""
        self.configs.append(config)
        self.save()

    def update(self, index: int, config: dict):
        """更新指定索引的配置"""
        if 0 <= index < len(self.configs):
            self.configs[index] = config
            self.save()

    def delete(self, index: int):
        """删除指定索引的配置"""
        if 0 <= index < len(self.configs):
            del self.configs[index]
            self.save()

    def get_all(self) -> list:
        return self.configs

    def get(self, index: int) -> dict:
        if 0 <= index < len(self.configs):
            return self.configs[index]
        return None

    def get_names(self) -> list:
        """返回所有API配置的名称列表，用于下拉菜单"""
        return [cfg.get("name", f"API-{i}") for i, cfg in enumerate(self.configs)]

    def move(self, index: int, direction: int):
        """移动配置顺序，direction=-1上移，+1下移"""
        new_index = index + direction
        if 0 <= index < len(self.configs) and 0 <= new_index < len(self.configs):
            self.configs[index], self.configs[new_index] = (
                self.configs[new_index],
                self.configs[index],
            )
            self.save()
            return new_index
        return None

    @staticmethod
    def test_connection(config: dict, timeout: int = 30) -> tuple:
        """
        测试API连接
        返回 (success: bool, message: str)
        """
        try:
            url = f"{config['base_url'].rstrip('/')}/chat/completions"
            payload = json.dumps({
                "model": config["model"],
                "messages": [{"role": "user", "content": "请回答：是"}],
                "temperature": 0.1,
                "max_tokens": 10,
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={
                "Authorization": f"Bearer {config['api_key']}",
                "Content-Type": "application/json",
            })
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"]
                return True, f"连接成功，模型返回：{content}"
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            return False, f"HTTP {e.code}: {err_body}"
        except urllib.error.URLError as e:
            return False, f"连接失败：{str(e.reason)}"
        except Exception as e:
            return False, f"连接失败：{str(e)}"

    @staticmethod
    def validate(config: dict) -> tuple:
        """验证配置字段完整性，返回 (valid: bool, message: str)"""
        required = ["name", "base_url", "api_key", "model"]
        for field in required:
            if not config.get(field, "").strip():
                return False, f"字段 '{field}' 不能为空"
        return True, ""
