#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
DeepSeek API - Provides an unofficial API for DeepSeek by reverse-engineering its web interface.
Copyright (C) 2025 smkttl

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published
by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
'''

from .DeepSeekChat import DeepSeekChat
from .DeepSeekChat.main import (
    MODEL_TYPE_DEFAULT,
    MODEL_TYPE_EXPERT,
    normalize_model_type,
    normalize_reasoning_effort,
    resolve_model_config,
)
from enum import Enum
import subprocess
import sys


class IOMethods(Enum):
    PRINT = 1
    RETURN = 2
    STREAMDOWN = 3


def DeepSeekChatExample(DS_SESSION_ID, AUTHORIZATION_TOKEN, message, mode,
                        thinking_enabled=False, search_enabled=False,
                        model_type=MODEL_TYPE_DEFAULT, reasoning_effort=None):
    '''Convenience entry point used by the CLI script.

    PRINT streams straight to the terminal from inside `send_message`, so the
    caller must not wrap this call in `print()`.
    '''
    if mode == IOMethods.STREAMDOWN:
        code = (
            "from DeepSeekAPI import DeepSeekChat; "
            "DeepSeekChat({sid!r},{token!r}).send_message("
            "{msg!r}, True, thinking_enabled={think!r}, search_enabled={search!r}, "
            "model_type={model!r}, reasoning_effort={effort!r})"
        ).format(
            sid=DS_SESSION_ID,
            token=AUTHORIZATION_TOKEN,
            msg=message,
            think=thinking_enabled,
            search=search_enabled,
            model=model_type,
            effort=reasoning_effort,
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            text=False,
        )
        from .streamdown import init, emit
        init()
        emit(proc.stdout)
        return

    ret = DeepSeekChat(DS_SESSION_ID, AUTHORIZATION_TOKEN).send_message(
        message,
        printing=(mode == IOMethods.PRINT),
        thinking_enabled=thinking_enabled,
        search_enabled=search_enabled,
        model_type=model_type,
        reasoning_effort=reasoning_effort,
    )
    if mode == IOMethods.PRINT:
        return
    return ret
