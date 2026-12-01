"""TI-MARL. Serving the actor does not require the training environment."""


def __getattr__(name):
    if name == "TIMARL":
        from algorithms.ti_marl.agent import TIMARL

        return TIMARL
    raise AttributeError(name)


__all__ = ["TIMARL"]
