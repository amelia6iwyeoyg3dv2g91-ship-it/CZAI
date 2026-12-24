import json
import os
import lark_oapi as lark
from lark_oapi.api.im.v1 import ListMessageRequest, ListMessageResponse


def main() -> None:
    app_id = os.getenv("FEISHU_APP_ID", "cli_aba672787eb85bdb").strip()
    app_secret = os.getenv("FEISHU_APP_SECRET", "JIWnXqQOckXOMGfgHyMbDdpiCMHqQLEG").strip()
    chat_id = os.getenv("FEISHU_CHAT_ID", "oc_dff34d86465c33d8a274720596b56fc7")

    if not app_id or not app_secret:
        raise RuntimeError("请先设置 FEISHU_APP_ID 和 FEISHU_APP_SECRET")

    client = (
        lark.Client.builder()
        .app_id(app_id)
        .app_secret(app_secret)
        .log_level(lark.LogLevel.DEBUG)
        .build()
    )

    request = (
        ListMessageRequest.builder()
        .container_id_type("chat")
        .container_id(chat_id)
        .sort_type("ByCreateTimeAsc")
        .page_size(20)
        .with_sender_name(False)
        .build()
    )

    response: ListMessageResponse = client.im.v1.message.list(request)
    if not response.success():
        raw_bytes = response.raw.content if (response.raw and response.raw.content) else b""
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        try:
            formatted = json.dumps(json.loads(raw_text), indent=4, ensure_ascii=False)
        except Exception:
            formatted = raw_text
        lark.logger.error(
            f"message.list failed: code={response.code}, msg={response.msg}, "
            f"log_id={response.get_log_id()}, resp=\n{formatted}"
        )
        return

    print(lark.JSON.marshal(response.data, indent=4))


if __name__ == "__main__":
    main()