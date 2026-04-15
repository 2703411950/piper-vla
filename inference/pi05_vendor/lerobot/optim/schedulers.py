import abc
import math
from dataclasses import dataclass

import draccus
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler


@dataclass
class LRSchedulerConfig(draccus.ChoiceRegistry, abc.ABC):
    num_warmup_steps: int | None

    @property
    def type(self) -> str:
        return self.get_choice_name(self.__class__)

    @abc.abstractmethod
    def build(self, optimizer: Optimizer, num_training_steps: int) -> LRScheduler | None:
        raise NotImplementedError


@LRSchedulerConfig.register_subclass("diffuser")
@dataclass
class DiffuserSchedulerConfig(LRSchedulerConfig):
    name: str = "cosine"
    num_warmup_steps: int | None = None

    def build(self, optimizer: Optimizer, num_training_steps: int) -> LambdaLR:
        from diffusers.optimization import get_scheduler

        return get_scheduler(self.name, optimizer=optimizer, num_warmup_steps=self.num_warmup_steps, num_training_steps=num_training_steps)


@LRSchedulerConfig.register_subclass("cosine_decay_with_warmup")
@dataclass
class CosineDecayWithWarmupSchedulerConfig(LRSchedulerConfig):
    num_warmup_steps: int
    num_decay_steps: int
    peak_lr: float
    decay_lr: float

    def build(self, optimizer: Optimizer, num_training_steps: int) -> LambdaLR:
        actual_warmup_steps = self.num_warmup_steps
        actual_decay_steps = min(self.num_decay_steps, num_training_steps)

        def lr_lambda(current_step):
            if current_step < actual_warmup_steps:
                if actual_warmup_steps <= 0:
                    return 1.0
                return float(current_step + 1) / float(actual_warmup_steps + 1)
            step = min(current_step, actual_decay_steps)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * step / actual_decay_steps))
            alpha = self.decay_lr / self.peak_lr
            return (1 - alpha) * cosine_decay + alpha

        return LambdaLR(optimizer, lr_lambda, -1)
