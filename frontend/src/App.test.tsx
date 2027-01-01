import { cleanup, render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import App from './App';

const runId = '01JRUN00000000000000000001';

const runResponse = {
  run_id: runId,
  task_id: 'task_42',
  task_statement: 'Synthesize recent results and report the key differences.',
  status: 'completed',
  arm: 'full',
  config: {
    config_id: 'cfg_01J999',
    team_size: 1,
    origin: 'estimator',
    topology: 'hub_and_spoke',
    roles: [
      {
        role: 'researcher',
        template_id: 'fast_cheap',
        model: 'gpt-4o-mini',
        temperature: 0.1,
        est_tokens: 1000,
        est_cost_usd: 0.001,
        est_wall_seconds: 5,
        est_calls: 1,
      },
    ],
    justification: 'Configured for the requested task.',
  },
  budget: {
    max_tokens: 25000,
    max_cost_usd: 0.12,
    max_wall_seconds: 60,
    max_calls: 15,
  },
  totals: {
    tokens: 14820,
    cost_usd: 0.0485,
    wall_seconds: 12.45,
    calls: 8,
    supervision_tokens: 1850,
    supervision_share: 0.125,
  },
  compliance: { tokens: true, cost: true, wall: true, calls: true, all: true },
  quality: { composite: null },
  replacements: 0,
  replacements_denied: 0,
};

const benchmarkSummary = {
  reference_arm: 'vanilla_fixed',
  arms: {
    full: {
      total_runs: 2,
      quality: { median: null, ci_95: [null, null] },
      cost_usd: { median: 0.05, ci_95: [0.04, 0.06] },
      tokens: { median: 12000, ci_95: [10000, 14000] },
      compliance_rate: 1,
      wilcoxon_p_value: null,
      effect_size: null,
      holm_adjusted_p_value: null,
    },
    vanilla_fixed: {
      total_runs: 2,
      quality: { median: null, ci_95: [null, null] },
      cost_usd: { median: 0.08, ci_95: [0.07, 0.09] },
      tokens: { median: 15000, ci_95: [14000, 16000] },
      compliance_rate: 0.5,
      wilcoxon_p_value: null,
      effect_size: null,
      holm_adjusted_p_value: null,
    },
  },
};

describe('OASIS React Dashboard (FR-25)', () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith('/events')) {
          return Promise.resolve(
            new Response(
              new ReadableStream({
                start(controller) {
                  controller.enqueue(new TextEncoder().encode('event: heartbeat\ndata: {}\n\n'));
                  controller.close();
                },
              }),
            ),
          );
        }
        if (url.includes('/v1/spend')) {
          return Promise.resolve(
            Response.json({
              cumulative_spend_usd: 15.2,
              ceiling_usd: 250,
              kill_multiplier: 1.2,
              kill_ceiling_usd: 300,
              ceiling_exceeded: false,
            }),
          );
        }
        if (url.includes('/decisions')) {
          return Promise.resolve(
            Response.json({
              run_id: runId,
              decisions: [
                {
                  decision_id: 'dec_01',
                  component: 'tce',
                  decision: 'Team Sized',
                  justification: 'Configuration recorded by the API.',
                  ts: new Date().toISOString(),
                },
              ],
            }),
          );
        }
        if (url.includes('/v1/metrics/summary')) {
          return Promise.resolve(Response.json(benchmarkSummary));
        }
        if (url.includes('/v1/runs/') && !url.endsWith('/events')) {
          return Promise.resolve(Response.json(runResponse));
        }
        if (url.includes('/v1/runs')) {
          return Promise.resolve(Response.json([]));
        }
        return Promise.reject(new Error(`Unknown endpoint: ${url}`));
      }),
    );
  });

  it('loads the requested run and displays API-backed budget and decision data', async () => {
    render(<App />);

    expect(screen.getByText('OASIS')).toBeInTheDocument();
    fireEvent.change(screen.getByRole('textbox', { name: 'Run ID to inspect' }), { target: { value: runId } });
    fireEvent.click(screen.getByRole('button', { name: /Inspect run/ }));

    expect(await screen.findByText('Run overview')).toBeInTheDocument();
    expect(screen.getByText('Resource guardrails')).toBeInTheDocument();
    expect(screen.getAllByText(/25,000/).length).toBeGreaterThan(0);
    expect(screen.getAllByText('Synthesize recent results and report the key differences.').length).toBeGreaterThan(0);
    expect(await screen.findByText(/Explainability & Decision Audit Log/i)).toBeInTheDocument();
    expect(screen.getByText('researcher')).toBeInTheDocument();
  });

  it('keeps budget denials visible and counts a confirmed swap only once', async () => {
    const details = {
      run_id: runId, step: 3, output_id: 'out-3', out_agent_id: 'worker',
      trigger_dimension: 'factuality', trigger_value: 0.2, threshold: 0.5,
      template_id: 'accurate_slow', handoff_tokens: 250, handoff_cost_usd: 0.0025,
      created_at: '2026-01-01T00:00:00Z',
    };
    const denial = {
      ...details, event_id: 'denial-1', outcome: 'denied_budget', reason: 'budget',
      decision: 'replacement_denied_budget', justification: 'Handoff exceeds remaining budget.',
    };
    const pending = {
      ...details, event_id: 'swap-1', outcome: 'pending', swap_mode: 'boundary',
      candidate_agent_id: 'next', justification: 'Waiting for a boundary.',
    };
    const applied = { ...pending, outcome: 'executed', in_agent_id: 'next' };
    const stream = [
      ['replacement_denied', denial], ['replacement', pending], ['replacement', applied],
      ['score_computed', {
        run_id: runId, score_id: 'score-1', output_id: 'out-3', layer: 'l3_verifier',
        composite: 0.75, details_json: { passed: 3 },
      }],
    ].map(([name, data]) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`).join('');
    const fetchMock = vi.mocked(fetch);
    const original = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation((input, options) => String(input).endsWith('/events')
      ? Promise.resolve(new Response(stream))
      : original(input, options));
    render(<App />);
    fireEvent.change(screen.getByRole('textbox', { name: 'Run ID to inspect' }), { target: { value: runId } });
    fireEvent.click(screen.getByRole('button', { name: /Inspect run/ }));
    expect(await screen.findByText(/replacement_denied_budget/)).toHaveTextContent('denial-1');
    expect(screen.getByText('Denied (budget)')).toBeInTheDocument();
    expect(screen.getByText('Handoff exceeds remaining budget.')).toBeInTheDocument();
    expect(screen.getByText('Executed')).toBeInTheDocument();
    expect(screen.queryByText('Pending')).toBeNull();
    expect(screen.getByText(/Total Swaps/)).toHaveTextContent('Total Swaps: 1');
    expect(screen.getByText('{"passed":3}')).toBeInTheDocument();
  });

  it('displays API benchmark summaries instead of hardcoded benchmark results', async () => {
    render(<App />);
    fireEvent.click(screen.getByText('Benchmark analysis'));

    expect(await screen.findByText('Experimental arms')).toBeInTheDocument();
    expect(screen.getAllByText('OASIS Full').length).toBeGreaterThan(0);
    expect(screen.getByText('Vanilla Fixed')).toBeInTheDocument();
    expect(screen.getByText('50.0%')).toBeInTheDocument();
    expect(screen.queryByText('0.882')).not.toBeInTheDocument();
  });

  it('shows run load errors without substituting demo data', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/v1/runs/') && !url.endsWith('/events')) {
          return Promise.resolve(new Response('not found', { status: 404, statusText: 'Not Found' }));
        }
        if (url.includes('/v1/runs')) {
          return Promise.resolve(Response.json([]));
        }
        if (url.includes('/decisions')) {
          return Promise.resolve(new Response('not found', { status: 404 }));
        }
        if (url.includes('/v1/spend')) {
          return Promise.resolve(
            Response.json({
              cumulative_spend_usd: 0,
              ceiling_usd: 250,
              kill_multiplier: 1.2,
              kill_ceiling_usd: 300,
              ceiling_exceeded: false,
            }),
          );
        }
        return Promise.resolve(new Response('', { status: 200 }));
      }),
    );
    render(<App />);
    fireEvent.change(screen.getByRole('textbox', { name: 'Run ID to inspect' }), { target: { value: runId } });
    fireEvent.click(screen.getByRole('button', { name: /Inspect run/ }));

    expect(await screen.findByRole('alert')).toHaveTextContent(/Fetching run failed \(404/);
    await waitFor(() => expect(screen.queryByText('Run overview')).not.toBeInTheDocument());
  });

  it('starts a run, observes updates, replays stored evidence, and supports keyboard tabs', async () => {
    const startedRunId = '01JSTART000000000000000001';
    const createdRun = {
      ...runResponse,
      run_id: startedRunId,
      status: 'running',
      replay_session_id: 'rep_01',
      quality: { composite: 0.85, l3_verifier: 0.9, l2_judge: 0.8, judge_model: 'gpt-4o-2024-11-20', rubric_version: 'r3' },
      best_output: { output_id: 'out-b1', content: 'Partial verified output.' },
    };
    let historyList: Record<string, unknown>[] = [];
    let eventCalls = 0;

    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method || 'GET';
        if (url.endsWith('/events')) {
          eventCalls += 1;
          return Promise.resolve(
            new Response(
              `event: run_completed\ndata: ${JSON.stringify({ run_id: startedRunId, status: 'completed' })}\n\n`,
            ),
          );
        }
        if (url.endsWith('/cancel') && method === 'POST') {
          return Promise.resolve(Response.json({ run_id: startedRunId, status: 'cancelled' }));
        }
        if (url.includes('/v1/runs') && method === 'POST') {
          historyList = [createdRun];
          return Promise.resolve(Response.json({ run_id: startedRunId, status: 'queued', events_url: `/v1/runs/${startedRunId}/events` }, { status: 202 }));
        }
        if (url.includes('/v1/runs?')) {
          return Promise.resolve(Response.json(historyList));
        }
        if (url.includes('/decisions')) {
          return Promise.resolve(Response.json({ decisions: [] }));
        }
        if (url.includes(`/v1/runs/${startedRunId}`)) {
          return Promise.resolve(Response.json({ ...createdRun, status: 'completed' }));
        }
        if (url.includes('/v1/spend')) {
          return Promise.resolve(Response.json({
            cumulative_spend_usd: 1.25, ceiling_usd: 100, kill_multiplier: 1.2, kill_ceiling_usd: 120, ceiling_exceeded: false,
          }));
        }
        if (url.includes('/v1/metrics/summary')) {
          return Promise.resolve(Response.json(benchmarkSummary));
        }
        return Promise.reject(new Error(`Unexpected fetch: ${method} ${url}`));
      }),
    );

    render(<App />);
    // Empty history state shown initially.
    expect(await screen.findByText(/No runs recorded yet/)).toBeInTheDocument();

    // Open New run form, verify custom accessible validation for blank statement and invalid budget.
    fireEvent.click(screen.getByRole('button', { name: /New run/i }));
    fireEvent.click(screen.getByRole('button', { name: /Start run/i }));
    expect(await screen.findByRole('alert')).toHaveTextContent(/Enter a task statement/i);

    fireEvent.change(screen.getByLabelText('Task statement'), { target: { value: 'Verify operator workflow' } });
    fireEvent.change(screen.getByLabelText('Max tokens'), { target: { value: '0' } });
    fireEvent.click(screen.getByRole('button', { name: /Start run/i }));
    expect(await screen.findByRole('alert')).toHaveTextContent(/positive integers/i);
    fireEvent.change(screen.getByLabelText('Max tokens'), { target: { value: '50000' } });
    fireEvent.click(screen.getByRole('button', { name: /Start run/i }));

    expect(await screen.findByText('Run overview')).toBeInTheDocument();
    expect(screen.getByText(/Origin rationale:/)).toBeInTheDocument();
    expect(screen.getByText('L3: 0.900')).toBeInTheDocument();
    expect(screen.getByText('gpt-4o-2024-11-20')).toBeInTheDocument();
    expect(screen.getByText('rep_01')).toBeInTheDocument();
    expect(screen.getByText(/Partial verified output/)).toBeInTheDocument();

    // Reloading history pulls the authoritative list back from GET /v1/runs.
    fireEvent.click(screen.getByRole('button', { name: /Refresh history/i }));
    expect((await screen.findAllByText(startedRunId)).length).toBeGreaterThanOrEqual(2);

    // Replaying evidence reloads the stream cleanly.
    const callsBeforeReplay = eventCalls;
    fireEvent.click(screen.getByRole('button', { name: /Replay evidence/i }));
    await waitFor(() => expect(eventCalls).toBeGreaterThan(callsBeforeReplay));

    // Keyboard navigation switches tabs via ArrowRight/ArrowLeft.
    const runTab = screen.getByRole('tab', { name: /Run monitor/i });
    runTab.focus();
    fireEvent.keyDown(runTab, { key: 'ArrowRight' });
    expect(screen.getByRole('tab', { name: /Benchmark analysis/i })).toHaveAttribute('aria-selected', 'true');
    expect(await screen.findByText('Experimental arms')).toBeInTheDocument();
    fireEvent.keyDown(screen.getByRole('tab', { name: /Benchmark analysis/i }), { key: 'ArrowLeft' });
    expect(screen.getByRole('tab', { name: /Run monitor/i })).toHaveAttribute('aria-selected', 'true');
  });

  it('cancels an active queued/running run from the header and refreshes status', async () => {
    const activeId = '01JACTIVE00000000000000001';
    const activeRun = { ...runResponse, run_id: activeId, status: 'running' };
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method || 'GET';
        if (url.endsWith('/events')) {
          return Promise.resolve(new Response('event: heartbeat\ndata: {}\n\n'));
        }
        if (url.endsWith('/cancel') && method === 'POST') {
          return Promise.resolve(Response.json({ run_id: activeId, status: 'cancelled' }));
        }
        if (url.includes('/v1/runs?')) {
          return Promise.resolve(Response.json([activeRun]));
        }
        if (url.includes('/decisions')) {
          return Promise.resolve(Response.json({ decisions: [] }));
        }
        if (url.includes(`/v1/runs/${activeId}`)) {
          return Promise.resolve(Response.json(activeRun));
        }
        if (url.includes('/v1/spend')) {
          return Promise.resolve(Response.json({
            cumulative_spend_usd: 0, ceiling_usd: 100, kill_multiplier: 1.2, kill_ceiling_usd: 120, ceiling_exceeded: false,
          }));
        }
        return Promise.reject(new Error(`Unexpected fetch: ${method} ${url}`));
      }),
    );

    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: 'Open' }));
    fireEvent.click(await screen.findByRole('button', { name: /Stop run/i }));
    await waitFor(() => expect(screen.queryByRole('button', { name: /Stop run/i })).not.toBeInTheDocument());
    expect(screen.getAllByText('cancelled').length).toBeGreaterThan(0);
  });

  it('deduplicates replayed budget_event entries against authoritative DecisionLog call_id', async () => {
    const dedupId = '01JDEDUP000000000000000001';
    const dedupRun = { ...runResponse, run_id: dedupId };
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith('/events')) {
          return Promise.resolve(
            new Response(
              `event: budget_event\ndata: ${JSON.stringify({ event_id: 'be-1', call_id: 'call-99', action: 'allow', dimension: 'tokens', justification: 'Duplicate live admission.' })}\n\n`,
            ),
          );
        }
        if (url.includes('/v1/runs?')) {
          return Promise.resolve(Response.json([dedupRun]));
        }
        if (url.includes('/decisions')) {
          return Promise.resolve(
            Response.json({
              decisions: [
                {
                  decision_id: 'dec-auth-1',
                  component: 'RBE',
                  decision: 'admit_productive',
                  inputs: { call_id: 'call-99' },
                  justification: 'Authoritative admission log.',
                  ts: '2026-01-01T00:00:00Z',
                },
              ],
            }),
          );
        }
        if (url.includes(`/v1/runs/${dedupId}`)) {
          return Promise.resolve(Response.json(dedupRun));
        }
        if (url.includes('/v1/spend')) {
          return Promise.resolve(Response.json({
            cumulative_spend_usd: 0, ceiling_usd: 100, kill_multiplier: 1.2, kill_ceiling_usd: 120, ceiling_exceeded: false,
          }));
        }
        return Promise.reject(new Error(`Unexpected fetch: ${url}`));
      }),
    );

    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: 'Open' }));
    expect(await screen.findByText('Authoritative admission log.')).toBeInTheDocument();
    expect(screen.queryByText('Duplicate live admission.')).not.toBeInTheDocument();
  });
});
