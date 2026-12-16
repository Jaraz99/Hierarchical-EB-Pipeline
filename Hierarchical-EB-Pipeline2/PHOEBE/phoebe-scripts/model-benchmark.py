import os
import time
import logging
import multiprocessing as mp
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as tck

import phoebe
from phoebe import u

# phoebe.multiprocessing_set_nprocs(1)

phoebe.progressbars_off()
logging.disable(logging.CRITICAL)

MIN_CPU_COUNT = os.cpu_count()-10
MAX_CPU_COUNT = os.cpu_count()

MODELS_PER_CPU = 20
PARAM_DISTS = {
    'q': phoebe.uniform(0.2, 8),
    'teffratio': phoebe.uniform(0.8, 1.2),
    'fillout_factor': phoebe.uniform(0.4, 0.7),
    'incl@binary': phoebe.uniform(60, 120, unit=u.degree)
}

def construct_bundle() -> phoebe.Bundle:
    b = phoebe.default_contact_binary()
    b.flip_constraint('pot', solve_for='requiv@primary')
    b.flip_constraint('fillout_factor', solve_for='pot')
    b.flip_constraint('teffratio', solve_for='teff@secondary')
    b.set_value(qualifier='ntriangles', value=5500)

    b.add_dataset('lc', compute_phases=phoebe.linspace(0, 1, 100), passband='TESS:T')

    for twig, dist in PARAM_DISTS.items():
        b.set_value(twig, value=dist.sample())

    return b

def benchmark_cpu(x) -> list[float]:
    executionTimes = []
    for _ in range(MODELS_PER_CPU):
        b = construct_bundle()
        start = time.perf_counter()
        b.run_compute()
        end = time.perf_counter()
        executionTimes.append(end - start)

    return executionTimes

def benchmark():
    mean_mps = []
    median_mps = []
    for cc in range(MIN_CPU_COUNT, MAX_CPU_COUNT+1):
        print("===================================")
        print(f"Benchmarking {cc} CPUs")
        with mp.Pool(cc) as pool:
            executionTimes = pool.map(benchmark_cpu, np.linspace(0, 1, cc, False))
        print(
            f"""Compute time per model (seconds)
            Min: {np.min(executionTimes)}
            Max: {np.max(executionTimes)}
            Mean: {np.mean(executionTimes)}
            Median: {np.median(executionTimes)}
            """)
        mean_mps.append(cc/np.mean(executionTimes))
        median_mps.append(cc/np.median(executionTimes))
    fig, ax = plt.subplots(1, 1)  
    ax.plot(np.linspace(MIN_CPU_COUNT, MAX_CPU_COUNT, num=len(mean_mps), endpoint=True), mean_mps, marker='.', label='Mean')
    ax.plot(np.linspace(MIN_CPU_COUNT, MAX_CPU_COUNT, num=len(median_mps), endpoint=True), median_mps, marker='.', label='Median')
    ax.xaxis.set_major_locator(tck.MultipleLocator(1)) 
    ax.set_xlabel("CPUs")
    ax.set_ylabel("Models per second")
    fig.legend()
    fig.savefig("models-per-second.png", bbox_inches='tight')
    print("Results saved to models-per-second.png")

if __name__ == "__main__":
    benchmark()