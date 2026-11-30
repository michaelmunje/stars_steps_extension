"""Per-scene seeded noise for stochastic learned crowds (STREAM, SocialVAE).

A learned crowd draws latent noise at every re-forecast. If those draws depend on the batch layout
(row index, padding, how many policy candidates share the batch), the robot-absent counterfactual
of a scene sees different noise from the robot-present run, and the counterfactual disruption
metric mixes the robot's effect with noise. Here every scene's noise is a fixed function of
``(scene name, salt)``: one CPU generator per scene draws a bank ``[R, slots, *shape]`` (R re-forecasts,
``slots`` agent slots) once, and every batch row of that scene reads the same bank. Rows of the same
scene therefore get identical draws, whatever else is in the batch.
"""
from __future__ import annotations

import zlib
from collections import OrderedDict

import torch


class SceneNoise:
    """``bank(names, device) -> [B, R, slots, *shape]`` standard-normal draws, identical for equal names."""

    def __init__(self, rounds: int, slots: int, shape: tuple[int, ...], salt: int = 0, cache: int = 512) -> None:
        self.rounds, self.slots, self.shape, self.salt = int(rounds), int(slots), tuple(shape), int(salt)
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._limit = int(cache)

    def _draw(self, name: str) -> torch.Tensor:
        if name in self._cache:
            self._cache.move_to_end(name)
            return self._cache[name]
        gen = torch.Generator(device="cpu").manual_seed((zlib.crc32(name.encode()) * 1_000_003 + self.salt) % (2 ** 63))
        value = torch.randn((self.rounds, self.slots, *self.shape), generator=gen)
        self._cache[name] = value
        if len(self._cache) > self._limit:
            self._cache.popitem(last=False)
        return value

    def bank(self, names: list[str], device) -> torch.Tensor:
        unique = list(dict.fromkeys(names))
        index = {n: i for i, n in enumerate(unique)}
        table = torch.stack([self._draw(n) for n in unique]).to(device)          # [U, R, slots, *shape]
        rows = torch.tensor([index[n] for n in names], device=device)
        return table, rows
