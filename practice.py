"""Chat front end for task-local lessons and immutable, offline-trained skills."""


def handle(messages, text):
    if text.startswith(("/study ", "/predict ", "/request ")):
        from meta_icl import handle

        return handle(messages, text)
    if text.startswith("/plan "):
        from trace_school import handle

        return handle(text)
    if text.lower().startswith(
        (
            "/say ",
            "pronounce ",
            "how do i pronounce ",
            "how do you pronounce ",
            "how to pronounce ",
            "/sequence ",
        )
    ):
        from sequence_memory import handle

        return handle(text)
