"""Eyes and ears: networks that read the policy's cues from the game's picture and sound, trained on recorded nights.

Nothing here reads game memory while playing. Memory only supplies the training labels (``ucnrl.bridge.cues``), and only for
what could be seen or heard at that moment.
"""
