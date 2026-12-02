import functools
import inspect
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from logging import Logger
from typing import ParamSpec, TypeVar, cast

__all__ = []

P = ParamSpec("P")
R = TypeVar("R")


def observe(logger: Logger) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def decorated_async(*args: P.args, **kwargs: P.kwargs) -> R:
                class_name = args[0].__class__.__name__ if args else "<function>"
                method_name: str = getattr(func, "__name__")
                child_logger = logger.getChild(class_name).getChild(method_name)
                transaction_id: str = str(uuid.uuid4())
                child_logger.info(
                    json.dumps(
                        {
                            "transaction_id": transaction_id,
                            "type": "start",
                            "class": class_name,
                            "method": method_name,
                            "logged_at": time.time_ns(),
                        }
                    )
                )
                try:
                    return await cast(Callable[P, Awaitable[R]], func)(*args, **kwargs)
                finally:
                    child_logger.info(
                        json.dumps(
                            {
                                "transaction_id": transaction_id,
                                "type": "end",
                                "class": class_name,
                                "method": method_name,
                                "logged_at": time.time_ns(),
                            }
                        )
                    )

            return cast(Callable[P, R], decorated_async)

        @functools.wraps(func)
        def decorated(*args: P.args, **kwargs: P.kwargs) -> R:
            class_name = args[0].__class__.__name__ if args else "<function>"
            method_name: str = getattr(func, "__name__")
            child_logger = logger.getChild(class_name).getChild(method_name)
            transaction_id: str = str(uuid.uuid4())
            child_logger.info(
                json.dumps(
                    {
                        "transaction_id": transaction_id,
                        "type": "start",
                        "class": class_name,
                        "method": method_name,
                        "logged_at": time.time_ns(),
                    }
                )
            )
            try:
                return func(*args, **kwargs)
            finally:
                child_logger.info(
                    json.dumps(
                        {
                            "transaction_id": transaction_id,
                            "type": "end",
                            "class": class_name,
                            "method": method_name,
                            "logged_at": time.time_ns(),
                        }
                    )
                )

        return decorated

    return decorator
