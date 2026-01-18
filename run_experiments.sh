#!/bin/bash
# =============================================================================
# PerfRec Experiment Scripts
# =============================================================================

set -e

export CUDA_VISIBLE_DEVICES=0

mkdir -p outputs logs figures

# =============================================================================
# Install Dependencies
# =============================================================================

install() {
    echo "Installing dependencies..."
    pip install torch numpy matplotlib tqdm
    pip install virtualTB
    pip install gym
    echo "Done!"
}

# =============================================================================
# Main Experiments
# =============================================================================

train() {
    echo "Running main experiments on VirtualTB..."
    
    SEEDS=(42 123 456 789 1011)
    
    for seed in "${SEEDS[@]}"; do
        echo ""
        echo "========================================"
        echo "Running seed=${seed}"
        echo "========================================"
        
        python experiment.py \
            --mode train \
            --env VirtualTB \
            --seed ${seed} \
            --flow_iterations 50000 \
            --q_iterations 50000 \
            --policy_iterations 50000 \
            --batch_size 256 \
            --lr 3e-4 \
            --distill_coef 1.0 \
            --advantage_threshold 30.0 \
            --eval_episodes 100 \
            --collect_episodes 1000 \
            --output_dir outputs/virtualtb/seed_${seed} \
            2>&1 | tee logs/virtualtb_seed${seed}.log
    done
    
    echo "Main experiments complete!"
}

# =============================================================================
# Ablation Study
# =============================================================================

ablation() {
    echo "Running ablation study..."
    
    python experiment.py \
        --mode ablation \
        --env VirtualTB \
        --seed 42 \
        --flow_iterations 50000 \
        --q_iterations 50000 \
        --policy_iterations 50000 \
        --output_dir outputs/ablation \
        2>&1 | tee logs/ablation.log
    
    echo "Ablation study complete!"
}

# =============================================================================
# Hyperparameter Study
# =============================================================================

hyperparameter() {
    echo "Running hyperparameter study..."
    
    python experiment.py \
        --mode hyperparameter \
        --env VirtualTB \
        --seed 42 \
        --flow_iterations 25000 \
        --q_iterations 25000 \
        --policy_iterations 25000 \
        --output_dir outputs/hyperparameter \
        2>&1 | tee logs/hyperparameter.log
    
    echo "Hyperparameter study complete!"
}

# =============================================================================
# Generate Figures
# =============================================================================

figures() {
    echo "Generating figures..."
    
    python << 'EOF'
import matplotlib.pyplot as plt
import numpy as np
import json
import os

os.makedirs('figures', exist_ok=True)

plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
    'figure.figsize': (6, 4.5),
    'axes.grid': True,
    'grid.alpha': 0.3,
})

hp_path = 'outputs/hyperparameter/hyperparameter_study.json'
if os.path.exists(hp_path):
    with open(hp_path, 'r') as f:
        hp_results = json.load(f)
    
    # Threshold analysis
    data = hp_results['threshold_study']
    thresholds = [d['threshold'] for d in data]
    r_avgs = [d['R_avg'] for d in data]
    r_stds = [d.get('R_avg_std', 0.1) for d in data]
    
    fig, ax = plt.subplots()
    ax.fill_between(thresholds, 
                    np.array(r_avgs) - np.array(r_stds),
                    np.array(r_avgs) + np.array(r_stds),
                    alpha=0.25, color='#2E86AB')
    ax.plot(thresholds, r_avgs, 'o-', lw=2, ms=8, color='#2E86AB')
    opt_idx = np.argmax(r_avgs)
    ax.scatter([thresholds[opt_idx]], [r_avgs[opt_idx]], s=200, c='#E94F37', marker='*', zorder=5)
    ax.set_xlabel('Advantage Threshold Percentile (%)')
    ax.set_ylabel(r'$R_{\mathrm{avg}}$')
    ax.set_xticks(thresholds)
    plt.tight_layout()
    plt.savefig('figures/threshold_analysis.pdf', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: figures/threshold_analysis.pdf")
    
    # Alpha analysis
    data = hp_results['alpha_study']
    alphas = [d['alpha'] for d in data]
    r_avgs = [d['R_avg'] for d in data]
    r_stds = [d.get('R_avg_std', 0.1) for d in data]
    
    fig, ax = plt.subplots()
    ax.axvspan(0.5, 2.0, alpha=0.15, color='#28A745', label='Stable region')
    ax.fill_between(alphas,
                    np.array(r_avgs) - np.array(r_stds),
                    np.array(r_avgs) + np.array(r_stds),
                    alpha=0.25, color='#28A745')
    ax.plot(alphas, r_avgs, 's-', lw=2, ms=8, color='#28A745')
    opt_idx = np.argmax(r_avgs)
    ax.scatter([alphas[opt_idx]], [r_avgs[opt_idx]], s=200, c='#E94F37', marker='*', zorder=5)
    ax.set_xlabel(r'Distillation Coefficient $\alpha$')
    ax.set_ylabel(r'$R_{\mathrm{avg}}$')
    ax.set_xscale('log')
    ax.set_xticks(alphas)
    ax.set_xticklabels([str(a) for a in alphas])
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('figures/alpha_analysis.pdf', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: figures/alpha_analysis.pdf")
else:
    print(f"No hyperparameter results found at {hp_path}")

print("Figure generation complete!")
EOF
    
    echo "Done!"
}

# =============================================================================
# Aggregate Results
# =============================================================================

aggregate() {
    echo "Aggregating results..."
    
    python << 'EOF'
import os
import json
import numpy as np

results = {'R_cumu': [], 'R_avg': [], 'Length': []}

for seed in [42, 123, 456, 789, 1011]:
    path = f'outputs/virtualtb/seed_{seed}/results_VirtualTB_seed{seed}.json'
    if os.path.exists(path):
        with open(path, 'r') as f:
            data = json.load(f)
            m = data['metrics']
            results['R_cumu'].append(m['R_cumu'])
            results['R_avg'].append(m['R_avg'])
            results['Length'].append(m['Length'])

if results['R_cumu']:
    print('=' * 70)
    print('Aggregated Results (mean ± std over seeds)')
    print('=' * 70)
    print(f"R_cumu: {np.mean(results['R_cumu']):.2f} ± {np.std(results['R_cumu']):.2f}")
    print(f"R_avg:  {np.mean(results['R_avg']):.4f} ± {np.std(results['R_avg']):.4f}")
    print(f"Length: {np.mean(results['Length']):.1f} ± {np.std(results['Length']):.1f}")
    print('=' * 70)
else:
    print("No results found. Run experiments first.")
EOF
    
    echo "Done!"
}

# =============================================================================
# Run All
# =============================================================================

all() {
    train
    ablation
    hyperparameter
    figures
    aggregate
}

# =============================================================================
# Help
# =============================================================================

help() {
    echo "PerfRec Experiment Scripts"
    echo ""
    echo "Usage: ./run_experiments.sh <command>"
    echo ""
    echo "Commands:"
    echo "  install       Install dependencies"
    echo "  train         Run main experiments (5 seeds)"
    echo "  ablation      Run ablation study"
    echo "  hyperparameter Run hyperparameter study"
    echo "  figures       Generate figures"
    echo "  aggregate     Aggregate and print results"
    echo "  all           Run everything"
    echo "  help          Show this message"
}

# =============================================================================
# Main
# =============================================================================

case "${1:-help}" in
    install) install ;;
    train) train ;;
    ablation) ablation ;;
    hyperparameter) hyperparameter ;;
    figures) figures ;;
    aggregate) aggregate ;;
    all) all ;;
    help) help ;;
    *) echo "Unknown command: $1"; help; exit 1 ;;
esac
```

---

## Summary of Changes

| Aspect | Before | After |
|--------|--------|-------|
| **Training** | Single end-to-end loop | Three separate stages |
| **Stage 1** | Part of joint training | `train_flow_policy()` |
| **Stage 2** | Part of joint training | `train_q_networks()` with frozen flow |
| **Stage 3** | Part of joint training | `train_one_step_policy()` with frozen flow + Q |
| **State Encoder** | Included | Removed (states from environment) |
| **Freezing** | Implicit | Explicit `param.requires_grad = False` |
| **Config** | Single `train_steps` | Separate `flow_iterations`, `q_iterations`, `policy_iterations` |

## File Structure
```
perfrec/
├── perfrec.py           # Model + Trainer (3-stage pipeline)
├── experiment.py        # Experiment runner
└── run_experiments.sh   # Shell scripts