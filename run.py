"""丝线Agent 论文参考实现启动入口"""

import sys
import traceback
from launch_utils import ensure_localhost_proxy_bypass

try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

try:
    ensure_localhost_proxy_bypass()
    from app import build_ui, CONFIG
    from app import OLIVE_THEME, CUSTOM_CSS
    app = build_ui()
    print(f"丝线Agent paper starting on {CONFIG.get('server', {}).get('host', '127.0.0.1')}:"
          f"{CONFIG.get('server', {}).get('port', 7860)}", flush=True)
    app.launch(
        server_name=CONFIG.get("server", {}).get("host", "127.0.0.1"),
        server_port=CONFIG.get("server", {}).get("port", 7860),
        share=False,
        inbrowser=True,
        theme=OLIVE_THEME,
        css=CUSTOM_CSS,
    )
except Exception as e:
    print(f"ERROR: {e}", flush=True)
    traceback.print_exc()
