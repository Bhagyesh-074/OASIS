import React, { useId, useState } from 'react';
import { History, Play, Plus, RefreshCw, RotateCcw } from 'lucide-react';
import { CreateRunPayload, RunDetail } from '../types';

interface RunHistoryProps {
  runs: RunDetail[];
  activeRunId: string;
  isLoading: boolean;
  isStarting: boolean;
  error: string | null;
  onRefresh: () => void;
  onSelectRun: (runId: string) => void;
  onReplayRun: (runId: string) => void;
  onStartRun: (payload: CreateRunPayload) => Promise<boolean>;
}

const statusClasses: Record<RunDetail['status'], string> = {
  queued: 'border-blue-400/20 bg-blue-400/10 text-blue-200',
  running: 'border-amber-400/20 bg-amber-400/10 text-amber-200',
  completed: 'border-emerald-400/20 bg-emerald-400/10 text-emerald-200',
  halted_budget: 'border-rose-400/20 bg-rose-400/10 text-rose-200',
  failed: 'border-rose-400/20 bg-rose-400/10 text-rose-200',
  cancelled: 'border-slate-400/20 bg-slate-400/10 text-slate-200',
};

const DOMAINS: CreateRunPayload['domain'][] = [
  'support_triage',
  'code_generation',
  'research_qa',
  'quant_analysis',
  'content_generation',
];

const ARMS = [
  'full',
  'vanilla_fixed',
  'tce_only',
  'rbe_only',
  'tce_rbe',
  'rtpm_re',
  'tce_rtpm_re',
  'rbe_rtpm_re',
  'monitor_only',
  'tce_rbe_monitor',
  'single_agent',
  'captainagent',
];

export const RunHistory: React.FC<RunHistoryProps> = ({
  runs,
  activeRunId,
  isLoading,
  isStarting,
  error,
  onRefresh,
  onSelectRun,
  onReplayRun,
  onStartRun,
}) => {
  const formId = useId();
  const [formOpen, setFormOpen] = useState(false);
  const [statement, setStatement] = useState('');
  const [domain, setDomain] = useState<CreateRunPayload['domain']>('support_triage');
  const [arm, setArm] = useState('full');
  const [framework, setFramework] = useState<CreateRunPayload['framework']>('langgraph');
  const [mode, setMode] = useState<CreateRunPayload['mode']>('replay');
  const [seed, setSeed] = useState('1');
  const [maxTokens, setMaxTokens] = useState('50000');
  const [maxCost, setMaxCost] = useState('0.25');
  const [maxWall, setMaxWall] = useState('120');
  const [maxCalls, setMaxCalls] = useState('25');
  const [formError, setFormError] = useState<string | null>(null);

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    setFormError(null);
    const trimmed = statement.trim();
    if (!trimmed) {
      setFormError('Enter a task statement before starting a run.');
      return;
    }
    const parsedSeed = Number(seed);
    const tokens = Number(maxTokens);
    const cost = Number(maxCost);
    const wall = Number(maxWall);
    const calls = Number(maxCalls);
    if (!Number.isInteger(parsedSeed) || parsedSeed < 1) {
      setFormError('Seed must be a positive integer.');
      return;
    }
    if (!Number.isInteger(tokens) || tokens < 1 || !Number.isInteger(calls) || calls < 1) {
      setFormError('Token and call budgets must be positive integers.');
      return;
    }
    if (!Number.isFinite(cost) || cost <= 0 || !Number.isFinite(wall) || wall <= 0) {
      setFormError('Cost and wall-time budgets must be positive finite numbers.');
      return;
    }
    const ok = await onStartRun({
      statement: trimmed,
      domain,
      arm,
      framework,
      mode,
      seed: parsedSeed,
      budget: {
        max_tokens: tokens,
        max_cost_usd: cost,
        max_wall_seconds: wall,
        max_calls: calls,
      },
      use_memory: arm === 'full',
      estimator: 'heuristic',
    });
    if (ok) {
      setStatement('');
      setFormOpen(false);
    }
  };

  return (
    <section
      aria-label="Run history and launch"
      className="rounded-2xl border border-white/[0.07] bg-gradient-to-br from-[#111a29] to-[#0d131e] p-5 sm:p-6"
    >
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold tracking-tight text-white">
            <History className="h-4 w-4 text-sky-300" />
            <span>Run history</span>
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Start a scripted or live run, switch between persisted executions, or replay recorded evidence.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onRefresh}
            disabled={isLoading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.09] bg-white/[0.03] px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-white/[0.06] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? 'animate-spin' : ''}`} />
            Refresh history
          </button>
          <button
            type="button"
            aria-expanded={formOpen}
            aria-controls={formId}
            onClick={() => setFormOpen((open) => !open)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-sky-300/20 bg-sky-400/10 px-3 py-2 text-xs font-semibold text-sky-100 transition hover:bg-sky-400/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
          >
            <Plus className="h-3.5 w-3.5" />
            New run
          </button>
        </div>
      </div>

      {formOpen && (
        <form
          id={formId}
          noValidate
          onSubmit={(e) => void handleSubmit(e)}
          className="mt-4 grid gap-3 rounded-xl border border-sky-300/15 bg-slate-950/50 p-4"
        >
          <div className="grid gap-1">
            <label htmlFor={`${formId}-statement`} className="text-[11px] font-medium text-slate-300">
              Task statement
            </label>
            <textarea
              id={`${formId}-statement`}
              rows={2}
              value={statement}
              onChange={(e) => setStatement(e.target.value)}
              placeholder="Describe the task to execute…"
              className="w-full rounded-lg border border-white/[0.09] bg-slate-950/80 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
            />
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
            <label className="grid gap-1 text-[11px] text-slate-400">
              Domain
              <select
                value={domain}
                onChange={(e) => setDomain(e.target.value as CreateRunPayload['domain'])}
                className="rounded-lg border border-white/[0.09] bg-slate-950/80 px-2.5 py-2 text-xs text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
              >
                {DOMAINS.map((d) => <option key={d} value={d}>{d}</option>)}
              </select>
            </label>
            <label className="grid gap-1 text-[11px] text-slate-400">
              Arm
              <select
                value={arm}
                onChange={(e) => setArm(e.target.value)}
                className="rounded-lg border border-white/[0.09] bg-slate-950/80 px-2.5 py-2 text-xs text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
              >
                {ARMS.map((a) => <option key={a} value={a}>{a}</option>)}
              </select>
            </label>
            <label className="grid gap-1 text-[11px] text-slate-400">
              Framework
              <select
                value={framework}
                onChange={(e) => setFramework(e.target.value as CreateRunPayload['framework'])}
                className="rounded-lg border border-white/[0.09] bg-slate-950/80 px-2.5 py-2 text-xs text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
              >
                <option value="langgraph">langgraph</option>
                <option value="autogen">autogen</option>
              </select>
            </label>
            <label className="grid gap-1 text-[11px] text-slate-400">
              Mode
              <select
                value={mode}
                onChange={(e) => setMode(e.target.value as CreateRunPayload['mode'])}
                className="rounded-lg border border-white/[0.09] bg-slate-950/80 px-2.5 py-2 text-xs text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
              >
                <option value="replay">replay</option>
                <option value="live">live</option>
              </select>
            </label>
            <label className="grid gap-1 text-[11px] text-slate-400">
              Seed
              <input
                type="number"
                min={1}
                step={1}
                value={seed}
                onChange={(e) => setSeed(e.target.value)}
                className="rounded-lg border border-white/[0.09] bg-slate-950/80 px-2.5 py-2 text-xs font-mono text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
              />
            </label>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <label className="grid gap-1 text-[11px] text-slate-400">
              Max tokens
              <input
                type="number"
                min={1}
                step={1}
                value={maxTokens}
                onChange={(e) => setMaxTokens(e.target.value)}
                className="rounded-lg border border-white/[0.09] bg-slate-950/80 px-2.5 py-2 text-xs font-mono text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
              />
            </label>
            <label className="grid gap-1 text-[11px] text-slate-400">
              Max cost (USD)
              <input
                type="number"
                min={0.0001}
                step="any"
                value={maxCost}
                onChange={(e) => setMaxCost(e.target.value)}
                className="rounded-lg border border-white/[0.09] bg-slate-950/80 px-2.5 py-2 text-xs font-mono text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
              />
            </label>
            <label className="grid gap-1 text-[11px] text-slate-400">
              Max wall (s)
              <input
                type="number"
                min={1}
                step="any"
                value={maxWall}
                onChange={(e) => setMaxWall(e.target.value)}
                className="rounded-lg border border-white/[0.09] bg-slate-950/80 px-2.5 py-2 text-xs font-mono text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
              />
            </label>
            <label className="grid gap-1 text-[11px] text-slate-400">
              Max calls
              <input
                type="number"
                min={1}
                step={1}
                value={maxCalls}
                onChange={(e) => setMaxCalls(e.target.value)}
                className="rounded-lg border border-white/[0.09] bg-slate-950/80 px-2.5 py-2 text-xs font-mono text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
              />
            </label>
          </div>
          {arm === 'captainagent' && framework !== 'autogen' && (
            <div role="note" className="rounded-lg border border-amber-400/20 bg-amber-400/[0.06] px-3 py-2 text-xs text-amber-200">
              CaptainAgent requires the AutoGen framework; switch Framework to autogen before starting.
            </div>
          )}
          {formError && (
            <div role="alert" className="rounded-lg border border-rose-400/20 bg-rose-400/10 px-3 py-2 text-xs text-rose-200">
              {formError}
            </div>
          )}
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setFormOpen(false)}
              className="rounded-lg border border-white/[0.09] px-3 py-2 text-xs text-slate-300 hover:bg-white/[0.05] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={isStarting}
              className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-300/25 bg-emerald-400/15 px-3.5 py-2 text-xs font-semibold text-emerald-100 hover:bg-emerald-400/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400/70 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {isStarting ? 'Starting…' : 'Start run'}
            </button>
          </div>
        </form>
      )}

      {error && (
        <div role="alert" className="mt-4 rounded-lg border border-rose-400/15 bg-rose-400/[0.06] px-3 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      {runs.length === 0 ? (
        <div className="mt-4 rounded-xl border border-dashed border-white/[0.09] bg-slate-950/20 px-4 py-6 text-center text-xs text-slate-500">
          {isLoading ? 'Loading run history…' : 'No runs recorded yet. Start a run above or paste a run ID.'}
        </div>
      ) : (
        <div className="mt-4 overflow-x-auto rounded-xl border border-white/[0.06]">
          <table className="w-full min-w-[680px] text-left text-xs">
            <thead className="bg-slate-950/60 text-[10px] uppercase tracking-[0.12em] text-slate-500">
              <tr>
                <th className="px-3 py-2.5">Run</th>
                <th className="px-3 py-2.5">Arm / Framework</th>
                <th className="px-3 py-2.5">Status</th>
                <th className="px-3 py-2.5">Tokens / Cost</th>
                <th className="px-3 py-2.5 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05]">
              {runs.map((item) => {
                const isActive = item.run_id === activeRunId;
                const isTerminal = ['completed', 'halted_budget', 'failed', 'cancelled'].includes(item.status);
                return (
                  <tr key={item.run_id} className={isActive ? 'bg-sky-400/[0.05]' : 'hover:bg-white/[0.02]'}>
                    <td className="px-3 py-2.5">
                      <div className="font-mono text-[11px] text-slate-200">{item.run_id}</div>
                      <div className="max-w-xs truncate text-[11px] text-slate-500">
                        {item.task_statement || item.task_id || 'Untitled task'}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] text-slate-400">
                      {item.arm || '—'} · {item.framework || '—'}
                    </td>
                    <td className="px-3 py-2.5">
                      <span className={`inline-flex rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase ${statusClasses[item.status]}`}>
                        {item.status.replace('_', ' ')}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] text-slate-300">
                      {item.totals.tokens.toLocaleString()} · ${item.totals.cost_usd.toFixed(4)}
                    </td>
                    <td className="px-3 py-2.5 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => onSelectRun(item.run_id)}
                          className="rounded border border-white/[0.09] px-2.5 py-1 text-[11px] text-slate-200 hover:bg-white/[0.06] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
                        >
                          Open
                        </button>
                        {isTerminal && (
                          <button
                            type="button"
                            onClick={() => onReplayRun(item.run_id)}
                            className="inline-flex items-center gap-1 rounded border border-sky-300/20 bg-sky-400/10 px-2.5 py-1 text-[11px] text-sky-100 hover:bg-sky-400/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/70"
                          >
                            <RotateCcw className="h-3 w-3" />
                            Replay
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
