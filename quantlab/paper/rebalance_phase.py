"""Schedule portfolio decisions while leaving daily engine risk actions intact."""
def on_phase(weight_fn,phase,lag,period=20):
    def scheduled(previous_day_index,scores,eligible,held,nav):
        signal_index=previous_day_index+1-lag
        if signal_index%period!=phase:
            return {}  # Engine contract: no discretionary target; daily risk rules still run.
        return weight_fn(previous_day_index,scores,eligible,held,nav)
    return scheduled
