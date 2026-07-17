"""Benchmark Echo State Network performance across reservoir sizes and seeds."""

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from ESN import ESN


NR_LIST = [50, 100, 150, 200, 300, 500]
SEED_LIST = [1, 2, 3, 4, 5]

LEAK_RATE = 0.3
SPECTRAL_RADIUS = 1.5
REGULARIZATION = 1e-8
BIAS_SCALING = 0.1


def prepare_data():
    data = np.concatenate([np.zeros(500), np.ones(500), np.zeros(500)]).reshape(-1, 1)
    inputData  = data[300:1300]
    targetData = data[100:1100]
    trX = inputData
    trY = targetData
    prX = inputData
    prY = targetData
    washout = 200

    return trX, trY, prX, prY, washout


def run_single(Nr, seed, trX, trY, prX, prY, washout):
    np.random.seed(seed)
    esn = ESN(
        Nr,
        leakRate=LEAK_RATE,
        spectralRadius=SPECTRAL_RADIUS,
        regularization=REGULARIZATION,
        biasScaling=BIAS_SCALING,
    )

    start = time.perf_counter()
    esn.train(trX, trY, washout)
    train_time = time.perf_counter() - start

    output = esn.predict(prX, prY)
    mse = np.mean((output[washout:].flatten() - prY[washout:].flatten()) ** 2)

    return {
        'Nr': Nr,
        'seed': seed,
        'mse': mse,
        'train_time': train_time,
        'output': output,
    }


def summarize_results(results):
    summary = []

    for Nr in NR_LIST:
        nr_results = [result for result in results if result['Nr'] == Nr]
        mses = np.array([result['mse'] for result in nr_results])
        train_times = np.array([result['train_time'] for result in nr_results])

        summary.append({
            'Nr': Nr,
            'MSE_mean': np.mean(mses),
            'MSE_std': np.std(mses),
            'MSE_min': np.min(mses),
            'MSE_max': np.max(mses),
            'time_mean': np.mean(train_times),
        })

    return summary


def print_detailed_table(results):
    print('Nr     seed    MSE          time(s)')
    print('----   ----    ---------    -------')

    for result in results:
        print(
            f"{result['Nr']:4d}   "
            f"{result['seed']:4d}    "
            f"{result['mse']:9.3e}    "
            f"{result['train_time']:7.3f}"
        )


def print_summary_table(summary):
    print()
    print('Nr     MSE_mean     MSE_std      MSE_min      MSE_max     time_mean')
    print('----   ---------    ---------    ---------    ---------   ---------')

    for row in summary:
        print(
            f"{row['Nr']:4d}   "
            f"{row['MSE_mean']:9.3e}    "
            f"{row['MSE_std']:9.3e}    "
            f"{row['MSE_min']:9.3e}    "
            f"{row['MSE_max']:9.3e}   "
            f"{row['time_mean']:7.3f}s"
        )


def plot_mse_trend(results, summary):
    Nr_values = np.array([row['Nr'] for row in summary])
    mse_mean = np.array([row['MSE_mean'] for row in summary])
    mse_std = np.array([row['MSE_std'] for row in summary])

    plt.figure()
    plt.errorbar(Nr_values, mse_mean, yerr=mse_std, fmt='o-', capsize=4, label='mean ± std')

    for Nr in NR_LIST:
        nr_mses = [result['mse'] for result in results if result['Nr'] == Nr]
        plt.scatter([Nr] * len(nr_mses), nr_mses, alpha=0.35, s=25)

    plt.xscale('log')
    plt.yscale('log')
    plt.title('Reservoir size vs prediction error (mean ± std over 5 seeds)')
    plt.xlabel('Reservoir size Nr')
    plt.ylabel('Test MSE')
    plt.grid(True, which='both', linestyle='--', alpha=0.4)
    plt.legend()


def representative_results(results, summary):
    representatives = []

    for row in summary:
        Nr = row['Nr']
        nr_results = [result for result in results if result['Nr'] == Nr]
        representative = min(
            nr_results,
            key=lambda result: abs(result['mse'] - row['MSE_mean']),
        )
        representatives.append(representative)

    return representatives


def plot_representative_predictions(representatives, prY):
    plt.figure()
    t = np.arange(len(prY))
    plt.plot(t, prY.flatten(), 'k', linewidth=2.5, label='Target')

    for result in representatives:
        plt.plot(
            t,
            result['output'].flatten(),
            linewidth=1.2,
            label=f"Nr={result['Nr']} (seed={result['seed']})",
        )

    plt.title('Representative predictions for each reservoir size')
    plt.xlabel('t')
    plt.ylim(-0.5, 1.5)
    plt.legend()


def plot_seed_variability(results, summary, prY):
    unstable = max(summary, key=lambda row: row['MSE_std'])
    unstable_Nr = unstable['Nr']
    nr_results = [result for result in results if result['Nr'] == unstable_Nr]

    plt.figure()
    t = np.arange(len(prY))

    for result in nr_results:
        plt.plot(
            t,
            result['output'].flatten(),
            linewidth=1.2,
            label=f"seed={result['seed']} (MSE={result['mse']:.3e})",
        )

    plt.plot(t, prY.flatten(), 'k', linewidth=2.5, label='Target')
    plt.title(f'Seed variability at Nr={unstable_Nr} (largest std)')
    plt.xlabel('t')
    plt.ylim(-0.5, 1.5)
    plt.legend()


def main():
    trX, trY, prX, prY, washout = prepare_data()
    results = []

    for Nr in NR_LIST:
        for seed in SEED_LIST:
            results.append(run_single(Nr, seed, trX, trY, prX, prY, washout))

    summary = summarize_results(results)
    print_detailed_table(results)
    print_summary_table(summary)

    representatives = representative_results(results, summary)
    plot_mse_trend(results, summary)
    plot_representative_predictions(representatives, prY)
    plot_seed_variability(results, summary, prY)
    plt.show()


if __name__ == '__main__':
    main()
