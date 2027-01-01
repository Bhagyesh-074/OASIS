import { afterEach, describe, expect, it, vi } from 'vitest';
import { cancelRun, createRun, fetchRuns, subscribeToRunEvents } from './api';

describe('run event stream client', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('preserves an existing terminal result when cancellation arrives late', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(
      Response.json({ run_id: 'run-1', status: 'completed' }),
    ));
    await expect(cancelRun('run-1')).resolves.toBe('completed');
  });

  it('authenticates the SSE fetch and parses CRLF-delimited events', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response('event: budget_event\r\ndata: {"action":"admit"}\r\n\r\n'),
    );
    vi.stubGlobal('fetch', fetchMock);
    const onEvent = vi.fn();
    const onConnected = vi.fn();
    const unsubscribe = subscribeToRunEvents('run-1', onEvent, vi.fn(), onConnected);

    await vi.waitFor(() => expect(onEvent).toHaveBeenCalledWith('budget_event', { action: 'admit' }));
    expect(onConnected).toHaveBeenCalledOnce();
    expect(fetchMock).toHaveBeenCalledWith(
      '/v1/runs/run-1/events',
      expect.objectContaining({
        headers: { 'X-API-Key': 'dev-local-key', Accept: 'text/event-stream' },
      }),
    );
    unsubscribe();
  });

  it('fetches run history, creates a run, and surfaces error envelope messages', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(Response.json([{ run_id: 'r1', status: 'completed' }]))
      .mockResolvedValueOnce(Response.json({ run_id: 'r2', status: 'queued', events_url: '/v1/runs/r2/events' }, { status: 202 }))
      .mockResolvedValueOnce(Response.json({ error: { code: 'adapter_unsupported', message: 'crewai unsupported' } }, { status: 422 }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(fetchRuns(10)).resolves.toEqual([{ run_id: 'r1', status: 'completed' }]);
    await expect(createRun({
      statement: 'Test',
      domain: 'support_triage',
      arm: 'full',
      framework: 'langgraph',
      mode: 'replay',
      seed: 1,
      budget: { max_tokens: 1000, max_cost_usd: 0.1, max_wall_seconds: 30, max_calls: 5 },
    })).resolves.toMatchObject({ run_id: 'r2', status: 'queued' });
    await expect(fetchRuns(10)).rejects.toThrow(/crewai unsupported/);
  });
});
