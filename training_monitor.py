"""
Training Monitor Module.

Provides real-time monitoring functions during training:
- CSV Logging: All metrics logged to a CSV file for offline analysis.
- Automatic Loss Curve Saving: Regularly generates PNG plots to visualize trends.
- Progress Bar Integration: tqdm displays smoothed loss and key metrics.
- Console Summaries: Formatted metric tables printed at regular intervals.
"""

import os
import csv
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


class TrainingMonitor:
    """
    Training monitor aggregating logging and visualization features.

    Args:
        log_dir (str): Directory for output logs (CSV, PNG).
        smoothing_window (int): Moving average window size for metric smoothing.
        csv_flush_interval (int): Flush CSV to disk every N steps.
        curve_save_interval (int): Save PNG curves every N steps.
        console_summary_interval (int): Print summary table every N steps.
        key_metrics (list): List of metric names to display in tqdm and console summary.
        resume_step (int): Resume training from given step number if > 0.
    """

    def __init__(self,
                 log_dir,
                 smoothing_window=50,
                 csv_flush_interval=25,
                 curve_save_interval=500,
                 console_summary_interval=100,
                 key_metrics=None,
                 resume_step=0):

        self.log_dir = log_dir
        self.smoothing_window = smoothing_window
        self.csv_flush_interval = csv_flush_interval
        self.curve_save_interval = curve_save_interval
        self.console_summary_interval = console_summary_interval

        self.key_metrics = key_metrics or [
            'loss', 'loss_v', 'loss_collide', 'loss_obj_avoidance',
            'success_rate', 'reach_rate', 'collision_free_rate', 'goal_progress', 'avg_speed', 'ar', 'task_score'
        ]

        self._windows = defaultdict(lambda: deque(maxlen=smoothing_window))
        self._history_steps = []
        self._history = defaultdict(list)

        self._csv_path = os.path.join(log_dir, 'metrics.csv')
        self._csv_file = None
        self._csv_writer = None
        self._csv_columns = None
        self._csv_buffer = []

        self._curve_dir = os.path.join(log_dir, 'curves')
        os.makedirs(self._curve_dir, exist_ok=True)

        self._start_time = time.time()
        self._last_step_time = time.time()
        self._step_times = deque(maxlen=100)

        if resume_step > 0:
            self._load_existing_csv(resume_step)

        print(f"[TrainingMonitor] CSV Log: {self._csv_path}")
        print(f"[TrainingMonitor] Loss Curves: {self._curve_dir}/")

    def step(self, iteration, loss, metrics, pbar=None):
        """
        Logs a single training step.

        Args:
            iteration (int): Current iteration index (0-based).
            loss (float): Scalar loss value.
            metrics (dict): Dictionary of metric values.
            pbar: Optional tqdm progress bar object.
        """
        step = iteration + 1
        now = time.time()
        step_time = now - self._last_step_time
        self._last_step_time = now
        self._step_times.append(step_time)

        all_metrics = {'loss': float(loss)}
        for k, v in metrics.items():
            try:
                all_metrics[k] = float(v)
            except (TypeError, ValueError):
                continue
        all_metrics['step_time'] = step_time
        all_metrics['lr'] = metrics.get('lr', 0.0)

        for k, v in all_metrics.items():
            self._windows[k].append(v)

        self._history_steps.append(step)
        for k, v in all_metrics.items():
            self._history[k].append(v)

        self._csv_buffer.append((step, all_metrics))

        if pbar is not None:
            pbar.set_postfix_str(self._format_tqdm(step), refresh=False)

        if step % self.csv_flush_interval == 0:
            self._flush_csv()

        if step % self.console_summary_interval == 0:
            self._print_summary(step)

        if step % self.curve_save_interval == 0:
            self._save_curves(step)

    def close(self):
        """Flushes buffers and closes log files upon training completion."""
        self._flush_csv()
        if len(self._history_steps) > 0:
            self._save_curves(self._history_steps[-1])
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
        print(f"[TrainingMonitor] Saved final curves and CSV log.")

    def get_smoothed(self, key):
        """Returns moving average value of a given metric key."""
        w = self._windows.get(key)
        if w is None or len(w) == 0:
            return 0.0
        return sum(w) / len(w)

    def _load_existing_csv(self, resume_step):
        """Loads historical data from an existing CSV log up to resume_step."""
        if not os.path.exists(self._csv_path):
            return

        try:
            rows_to_keep = []
            columns = None
            with open(self._csv_path, 'r', newline='') as f:
                reader = csv.DictReader(f)
                columns = reader.fieldnames
                if not columns or 'step' not in columns:
                    return
                for row in reader:
                    try:
                        step = int(row['step'])
                    except (ValueError, TypeError):
                        continue
                    if step <= resume_step:
                        rows_to_keep.append(row)

            if not columns:
                return

            self._csv_columns = columns

            for row in rows_to_keep:
                step = int(row['step'])
                self._history_steps.append(step)
                for k in columns:
                    if k == 'step':
                        continue
                    val_str = row.get(k, '')
                    if val_str:
                        try:
                            val = float(val_str)
                            self._history[k].append(val)
                        except (ValueError, TypeError):
                            pass

            tail = rows_to_keep[-self.smoothing_window:]
            for row in tail:
                for k in columns:
                    if k == 'step':
                        continue
                    val_str = row.get(k, '')
                    if val_str:
                        try:
                            self._windows[k].append(float(val_str))
                        except (ValueError, TypeError):
                            pass

            with open(self._csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(rows_to_keep)

            self._csv_file = open(self._csv_path, 'a', newline='')
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=columns,
                                               extrasaction='ignore')

            n = len(self._history_steps)
            if n > 0:
                print(f"[TrainingMonitor] Restored {n} steps from CSV (steps 1-{self._history_steps[-1]})")
            else:
                print(f"[TrainingMonitor] No CSV steps <= {resume_step}, starting fresh.")
        except Exception as e:
            print(f"[TrainingMonitor] Warning: Failed to restore CSV ({e}), recreating.")
            self._csv_file = None
            self._csv_writer = None
            self._csv_columns = None

    def _format_tqdm(self, step):
        """Formats tqdm postfix string with smoothed loss and key metrics."""
        parts = []

        loss_sm = self.get_smoothed('loss')
        parts.append(f'L={loss_sm:.3f}')

        for sub in ['loss_v', 'loss_collide', 'loss_obj_avoidance']:
            val = self.get_smoothed(sub)
            if val > 0:
                short_name = sub.replace('loss_', '')
                parts.append(f'{short_name}={val:.3f}')

        sr = self.get_smoothed('success_rate')
        if sr > 0:
            parts.append(f'SR={sr:.0%}')

        ar = self.get_smoothed('ar')
        if ar > 0:
            parts.append(f'AR={ar:.2f}')

        if len(self._step_times) > 0:
            avg_time = sum(self._step_times) / len(self._step_times)
            parts.append(f'{avg_time:.2f}s/it')

        return ' | '.join(parts)

    def _flush_csv(self):
        """Flushes buffer to disk."""
        if not self._csv_buffer:
            return

        all_keys = set()
        for _, m in self._csv_buffer:
            all_keys.update(m.keys())

        if self._csv_file is None:
            self._csv_columns = ['step'] + sorted(all_keys)
            self._csv_file = open(self._csv_path, 'w', newline='')
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._csv_columns,
                                               extrasaction='ignore')
            self._csv_writer.writeheader()
        else:
            new_keys = all_keys - set(self._csv_columns[1:])
            if new_keys:
                self._csv_file.close()
                self._csv_columns = ['step'] + sorted(
                    set(self._csv_columns[1:]) | new_keys
                )
                self._csv_file = open(self._csv_path, 'w', newline='')
                self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._csv_columns,
                                                   extrasaction='ignore')
                self._csv_writer.writeheader()
                for idx, s in enumerate(self._history_steps[:-len(self._csv_buffer)]):
                    row = {'step': s}
                    for k in self._csv_columns[1:]:
                        if k in self._history and idx < len(self._history[k]):
                            row[k] = self._history[k][idx]
                    self._csv_writer.writerow(row)

        for step, m in self._csv_buffer:
            row = {'step': step}
            row.update(m)
            self._csv_writer.writerow(row)

        self._csv_file.flush()
        self._csv_buffer.clear()

    def _print_summary(self, step):
        """Prints a summary table to the console."""
        elapsed = time.time() - self._start_time
        elapsed_str = str(timedelta(seconds=int(elapsed)))

        if len(self._step_times) > 0:
            avg_time = sum(self._step_times) / len(self._step_times)
        else:
            avg_time = 0

        print(f"\n{'─' * 65}")
        print(f"  # Iter {step:>6d}  |  Elapsed {elapsed_str}  |  {avg_time:.2f} s/it")
        print(f"{'─' * 65}")

        groups = {
            '# Loss Terms': ['loss', 'loss_v', 'loss_v_pred', 'loss_collide',
                             'loss_obj_avoidance', 'loss_d_acc', 'loss_d_jerk',
                             'loss_speed', 'loss_ground_affinity', 'loss_bias'],
            '# Performance Metrics': ['success_rate', 'reach_rate', 'collision_free_rate',
                                       'goal_progress', 'goal_distance_best', 'goal_distance_final',
                                       'avg_speed', 'max_speed', 'ar', 'task_score'],
            '# Performance / Speed': ['step_time', 'lr'],
        }

        for group_name, keys in groups.items():
            displayed = []
            for k in keys:
                w = self._windows.get(k)
                if w is None or len(w) == 0:
                    continue
                val = sum(w) / len(w)
                if k in {'success_rate', 'reach_rate', 'collision_free_rate', 'goal_progress'}:
                    displayed.append(f"  {k:25s}  {val:>10.1%}")
                elif k == 'lr':
                    displayed.append(f"  {k:25s}  {val:>10.2e}")
                elif k == 'step_time':
                    displayed.append(f"  {k:25s}  {val:>10.3f} s")
                else:
                    displayed.append(f"  {k:25s}  {val:>10.4f}")

            if displayed:
                print(f"  {group_name}:")
                for line in displayed:
                    print(line)

        print(f"{'─' * 65}\n")

    def _save_curves(self, step):
        """Saves loss and metric curves to a PNG image file."""
        if len(self._history_steps) < 2:
            return

        steps = np.array(self._history_steps)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Training Curves (iter {step})', fontsize=14)

        ax = axes[0, 0]
        if 'loss' in self._history:
            vals = np.array(self._history['loss'])
            ax.plot(steps, vals, alpha=0.3, color='C0', linewidth=0.5)
            if len(vals) >= 10:
                smoothed = self._moving_average(vals, min(50, len(vals) // 3))
                ax.plot(steps[len(steps)-len(smoothed):], smoothed, color='C0', linewidth=2, label='smoothed')
            ax.set_title('Total Loss')
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Loss')
            ax.legend()
            ax.grid(True, alpha=0.3)

        ax = axes[0, 1]
        sub_losses = ['loss_v', 'loss_collide', 'loss_obj_avoidance', 'loss_v_pred']
        for i, key in enumerate(sub_losses):
            if key in self._history and len(self._history[key]) > 0:
                vals = np.array(self._history[key])
                if len(vals) >= 10:
                    smoothed = self._moving_average(vals, min(50, len(vals) // 3))
                    ax.plot(steps[len(steps)-len(smoothed):], smoothed,
                            label=key.replace('loss_', ''), linewidth=1.5)
                else:
                    ax.plot(steps[:len(vals)], vals, label=key.replace('loss_', ''), linewidth=1)
        ax.set_title('Sub-Losses')
        ax.set_xlabel('Iteration')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        ax = axes[1, 0]
        for key, label, color in [
            ('success_rate', 'Strict Success Rate', 'C2'),
            ('reach_rate', 'Reach Rate', 'C6'),
            ('task_score', 'Task Score', 'C3'),
        ]:
            if key in self._history and len(self._history[key]) > 0:
                vals = np.array(self._history[key])
                ax.plot(steps[:len(vals)], vals, alpha=0.2, color=color, linewidth=0.5)
                if len(vals) >= 10:
                    smoothed = self._moving_average(vals, min(50, len(vals) // 3))
                    ax.plot(steps[len(steps)-len(smoothed):], smoothed,
                            color=color, linewidth=2, label=label)
        ax.set_title('Strict Success / Reach / Task Score')
        ax.set_xlabel('Iteration')
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[1, 1]
        for key, label, color in [('avg_speed', 'Avg Speed', 'C4'), ('max_speed', 'Max Speed', 'C5')]:
            if key in self._history and len(self._history[key]) > 0:
                vals = np.array(self._history[key])
                if len(vals) >= 10:
                    smoothed = self._moving_average(vals, min(50, len(vals) // 3))
                    ax.plot(steps[len(steps)-len(smoothed):], smoothed,
                            color=color, linewidth=2, label=label)
                else:
                    ax.plot(steps[:len(vals)], vals, color=color, label=label, linewidth=1)
        ax.set_title('Speed Metrics')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('m/s')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self._curve_dir, 'latest.png')
        fig.savefig(save_path, dpi=120, bbox_inches='tight')
        milestone_path = os.path.join(self._curve_dir, f'curves_{step:06d}.png')
        fig.savefig(milestone_path, dpi=120, bbox_inches='tight')
        plt.close(fig)

    @staticmethod
    def _moving_average(data, window):
        """1D moving average function."""
        if window <= 1 or len(data) < window:
            return data
        cumsum = np.cumsum(data)
        cumsum[window:] = cumsum[window:] - cumsum[:-window]
        return cumsum[window - 1:] / window
