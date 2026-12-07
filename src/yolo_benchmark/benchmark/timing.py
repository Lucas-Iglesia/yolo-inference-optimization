"""Wall-clock latency of one completed inference, in milliseconds."""
from time import perf_counter


def measure_inference(backend, inputs, *, warmup_iterations, measurement_iterations,
                      repetitions, before_measure=None, after_measure=None):
    for name, value, minimum in (("warmup_iterations", warmup_iterations, 0),
                                 ("measurement_iterations", measurement_iterations, 1),
                                 ("repetitions", repetitions, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    rows = []
    for repetition in range(repetitions):
        for _ in range(warmup_iterations):
            output = backend.infer(inputs)
            backend.synchronize()
            del output
        backend.synchronize()
        if before_measure:
            before_measure()
        for iteration in range(measurement_iterations):
            backend.synchronize()
            start = perf_counter()
            output = backend.infer(inputs)
            backend.synchronize()
            elapsed_ms = (perf_counter() - start) * 1000
            # Release the previous output outside the next timed interval.
            del output
            rows.append({"repetition": repetition, "iteration": iteration,
                         "latency_ms": elapsed_ms})
        if after_measure:
            after_measure()
    return rows
