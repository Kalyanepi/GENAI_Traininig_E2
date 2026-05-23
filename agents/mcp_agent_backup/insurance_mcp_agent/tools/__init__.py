from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseTool(ABC):

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def schema(self) -> Dict:
        ...

    @abstractmethod
    def run(self, **kwargs) -> Any:
        ...