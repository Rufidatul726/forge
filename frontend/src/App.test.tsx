import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import App from './App'

function jsonResponse(payload: unknown, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
  } as Response
}

describe('Forge dashboard and chat', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  afterEach(() => {
    cleanup()
  })

  it('shows an honest offline state when dashboard requests fail', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => {
      throw new Error('Network unavailable')
    }))

    render(<App />)

    expect(await screen.findByText('Not connected')).toBeInTheDocument()
    expect(screen.getByText('Network unavailable')).toBeInTheDocument()
  })

  it('can configure a key, create a session, and submit a read-only task', async () => {
    const sessionId = 'a'.repeat(32)
    const fetchMock = vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
      const url = String(input)
      const method = options?.method ?? 'GET'

      if (url.endsWith('/health')) return jsonResponse({ status: 'ok', service: 'forge-api' })
      if (url.endsWith('/providers')) {
        return jsonResponse({
          default_model: 'ollama',
          providers: [{ name: 'ollama', kind: 'local', configured: true }],
        })
      }
      if (url.endsWith('/sessions') && method === 'POST') {
        return jsonResponse({
          id: sessionId,
          title: 'New chat',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 0,
        })
      }
      if (url.endsWith(`/sessions/${sessionId}`) && method === 'GET') {
        return jsonResponse({
          id: sessionId,
          title: 'New chat',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 2,
          turns: [
            { role: 'user', content: 'Explain main.py', created_at: '2026-11-21T00:00:00Z' },
            { role: 'assistant', content: 'main.py starts the application.', created_at: '2026-11-21T00:00:01Z' },
          ],
          outcomes: [],
        })
      }
      if (url.endsWith('/sessions') && method === 'GET') {
        return jsonResponse([{
          id: sessionId,
          title: 'New chat',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 2,
        }])
      }
      if (url.endsWith('/agent/tasks') && method === 'POST') {
        return jsonResponse({
          generation: { model: 'qwen2.5-coder:7b', content: 'main.py starts the application.', done: true },
          workspace_root: '/workspace',
          context_paths: ['main.py'],
          session_id: sessionId,
          read_only: true,
        })
      }
      throw new Error(`Unexpected request: ${method} ${url}`)
    })
    vi.stubGlobal('fetch', fetchMock)

    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByRole('button', { name: 'Settings' }))
    await user.type(screen.getByLabelText('Forge API key'), 'b'.repeat(40))
    await user.click(screen.getByRole('button', { name: 'Continue to workspace' }))

    await waitFor(() => expect(screen.getByRole('heading', { name: 'New conversation' })).toBeInTheDocument())
    await user.click(screen.getByRole('button', { name: 'New chat' }))

    await waitFor(() => expect(screen.getByRole('heading', { name: 'New chat' })).toBeInTheDocument())
    await user.type(screen.getByLabelText('Task prompt'), 'Explain main.py')
    await user.click(screen.getByRole('button', { name: 'Ask Forge' }))

    await waitFor(() => expect(screen.getByText('main.py starts the application.')).toBeInTheDocument())

    const taskCall = fetchMock.mock.calls.find(([url, options]) =>
      String(url).endsWith('/agent/tasks') && options?.method === 'POST'
    )
    expect(taskCall).toBeDefined()
  })

  it('shows a sanitized API error after session loading fails', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/health')) return jsonResponse({ status: 'ok', service: 'forge-api' })
      if (url.endsWith('/providers')) {
        return jsonResponse({ default_model: 'ollama', providers: [] })
      }
      if (url.endsWith('/sessions')) {
        return jsonResponse({
          error: { message: 'A valid API key is required.' },
        }, 401)
      }
      throw new Error(`Unexpected request: ${url}`)
    }))

    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByRole('button', { name: 'Settings' }))
    await user.type(screen.getByLabelText('Forge API key'), 'b'.repeat(40))
    await user.click(screen.getByRole('button', { name: 'Continue to workspace' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('A valid API key is required.')
  })

  it('can cancel an in-progress task', async () => {
    const sessionId = 'c'.repeat(32)
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
      const url = String(input)
      const method = options?.method ?? 'GET'
      if (url.endsWith('/health')) return jsonResponse({ status: 'ok', service: 'forge-api' })
      if (url.endsWith('/providers')) {
        return jsonResponse({ default_model: 'ollama', providers: [] })
      }
      if (url.endsWith('/sessions') && method === 'GET') return jsonResponse([])
      if (url.endsWith('/sessions') && method === 'POST') {
        return jsonResponse({
          id: sessionId,
          title: 'Review request',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 0,
        })
      }
      if (url.endsWith(`/sessions/${sessionId}`) && method === 'GET') {
        return jsonResponse({
          id: sessionId,
          title: 'Review request',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 0,
          turns: [],
          outcomes: [],
        })
      }
      if (url.endsWith('/agent/tasks') && method === 'POST') {
        return new Promise<Response>((_resolve, reject) => {
          options?.signal?.addEventListener('abort', () => {
            reject(new DOMException('Aborted', 'AbortError'))
          })
        })
      }
      throw new Error(`Unexpected request: ${method} ${url}`)
    }))

    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByRole('button', { name: 'Settings' }))
    await user.type(screen.getByLabelText('Forge API key'), 'b'.repeat(40))
    await user.click(screen.getByRole('button', { name: 'Continue to workspace' }))
    await user.click(await screen.findByRole('button', { name: 'New chat' }))
    await user.type(screen.getByLabelText('Task prompt'), 'Review this repository')
    await user.click(screen.getByRole('button', { name: 'Ask Forge' }))

    await user.click(await screen.findByRole('button', { name: 'Cancel' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Task cancelled.')
  })

  it('sends one task when the prompt is submitted twice', async () => {
    const sessionId = 'e'.repeat(32)
    const taskRequests: RequestInit[] = []
    const sessionRequests: RequestInit[] = []
    let finishTask: (() => void) | null = null
    const summary = {
      id: sessionId,
      title: 'Double submit',
      created_at: '2026-11-21T00:00:00Z',
      updated_at: '2026-11-21T00:00:00Z',
      turn_count: 0,
    }

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
      const url = String(input)
      const method = options?.method ?? 'GET'
      if (url.endsWith('/health')) return jsonResponse({ status: 'ok', service: 'forge-api' })
      if (url.endsWith('/providers')) return jsonResponse({ default_model: 'ollama', providers: [] })
      if (url.endsWith('/sessions') && method === 'GET') return jsonResponse([])
      if (url.endsWith('/sessions') && method === 'POST') {
        sessionRequests.push(options ?? {})
        return jsonResponse(summary)
      }
      if (url.endsWith(`/sessions/${sessionId}`) && method === 'GET') {
        return jsonResponse({ ...summary, turns: [], outcomes: [] })
      }
      if (url.endsWith('/agent/tasks') && method === 'POST') {
        taskRequests.push(options ?? {})
        // Hold the task open so every later submit arrives while it runs.
        return new Promise<Response>((resolve) => {
          finishTask = () => resolve(jsonResponse({
            generation: { model: 'qwen2.5-coder:7b', content: 'Done.', done: true },
            workspace_root: '/workspace',
            context_paths: [],
            session_id: sessionId,
            read_only: true,
          }))
        })
      }
      throw new Error(`Unexpected request: ${method} ${url}`)
    }))

    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByRole('button', { name: 'Settings' }))
    await user.type(screen.getByLabelText('Forge API key'), 'b'.repeat(40))
    await user.click(screen.getByRole('button', { name: 'Continue to workspace' }))
    await waitFor(() => expect(screen.getByRole('heading', { name: 'New conversation' })).toBeInTheDocument())

    const promptBox = screen.getByLabelText('Task prompt')
    await user.type(promptBox, 'Explain main.py')
    const form = promptBox.closest('form') as HTMLFormElement

    // Two submits in the same tick, before React re-renders with running set:
    // a fast double Enter or double click can deliver them like this.
    act(() => {
      form.requestSubmit()
      form.requestSubmit()
    })
    // And a third once the UI shows the task as running.
    await user.type(promptBox, '{Enter}')

    await waitFor(() => expect(taskRequests).toHaveLength(1))
    expect(sessionRequests).toHaveLength(1)

    await act(async () => finishTask?.())
    await waitFor(() => expect(screen.getByRole('button', { name: 'Ask Forge' })).toBeInTheDocument())
    expect(taskRequests).toHaveLength(1)
    expect(sessionRequests).toHaveLength(1)
  })

  it('can submit a streaming agent task and observe real-time output', async () => {
    const sessionId = 'd'.repeat(32)
    const encoder = new TextEncoder()
    const sseChunks = [
      'data: {"content": "Streaming ", "done": false}\n\n',
      'data: {"content": "explanation of code.", "done": false}\n\n',
      `data: {"content": "", "done": true, "session_id": "${sessionId}"}\n\n`,
    ]

    const fetchMock = vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
      const url = String(input)
      const method = options?.method ?? 'GET'

      if (url.endsWith('/health')) return jsonResponse({ status: 'ok', service: 'forge-api' })
      if (url.endsWith('/providers')) return jsonResponse({ default_model: 'ollama', providers: [] })
      if (url.endsWith('/sessions') && method === 'GET') {
        return jsonResponse([{
          id: sessionId,
          title: 'Streaming test',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 0,
        }])
      }
      if (url.endsWith(`/sessions/${sessionId}`) && method === 'GET') {
        return jsonResponse({
          id: sessionId,
          title: 'Streaming test',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 2,
          turns: [
            { role: 'user', content: 'Stream code review', created_at: '2026-11-21T00:00:00Z' },
            { role: 'assistant', content: 'Streaming explanation of code.', created_at: '2026-11-21T00:00:01Z' },
          ],
          outcomes: [],
        })
      }
      if (url.endsWith('/agent/tasks/stream') && method === 'POST') {
        const stream = new ReadableStream({
          start(controller) {
            for (const chunk of sseChunks) {
              controller.enqueue(encoder.encode(chunk))
            }
            controller.close()
          },
        })
        return {
          ok: true,
          status: 200,
          headers: new Headers({ 'Content-Type': 'text/event-stream' }),
          body: stream,
        } as unknown as Response
      }
      throw new Error(`Unexpected request: ${method} ${url}`)
    })
    vi.stubGlobal('fetch', fetchMock)

    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByRole('button', { name: 'Settings' }))
    await user.type(screen.getByLabelText('Forge API key'), 'b'.repeat(40))
    await user.click(screen.getByRole('button', { name: 'Continue to workspace' }))

    await user.click(await screen.findByRole('button', { name: /Streaming test/ }))
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Streaming test' })).toBeInTheDocument())

    await user.click(screen.getByText('Task options'))
    await user.click(screen.getByLabelText('Stream response'))
    await user.type(screen.getByLabelText('Task prompt'), 'Stream code review')
    await user.click(screen.getByRole('button', { name: 'Ask Forge' }))

    await waitFor(() => expect(screen.getByText('Streaming explanation of code.')).toBeInTheDocument())
    const streamCall = fetchMock.mock.calls.find(([url, options]) =>
      String(url).endsWith('/agent/tasks/stream') && options?.method === 'POST'
    )
    expect(streamCall).toBeDefined()
  })

  it('can delete an active session', async () => {
    const sessionId = 'e'.repeat(32)
    let sessionDeleted = false

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
      const url = String(input)
      const method = options?.method ?? 'GET'

      if (url.endsWith('/health')) return jsonResponse({ status: 'ok', service: 'forge-api' })
      if (url.endsWith('/providers')) return jsonResponse({ default_model: 'ollama', providers: [] })
      if (url.endsWith(`/sessions/${sessionId}`) && method === 'DELETE') {
        sessionDeleted = true
        return { ok: true, status: 204 } as Response
      }
      if (url.endsWith(`/sessions/${sessionId}`) && method === 'GET') {
        return jsonResponse({
          id: sessionId,
          title: 'Session to delete',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 1,
          turns: [{ role: 'user', content: 'Hello', created_at: '2026-11-21T00:00:00Z' }],
          outcomes: [],
        })
      }
      if (url.endsWith('/sessions') && method === 'GET') {
        return jsonResponse(sessionDeleted ? [] : [{
          id: sessionId,
          title: 'Session to delete',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 1,
        }])
      }
      throw new Error(`Unexpected request: ${method} ${url}`)
    }))

    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByRole('button', { name: 'Settings' }))
    await user.type(screen.getByLabelText('Forge API key'), 'b'.repeat(40))
    await user.click(screen.getByRole('button', { name: 'Continue to workspace' }))

    await user.click(await screen.findByRole('button', { name: /Session to delete/ }))
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Session to delete' })).toBeInTheDocument())

    await user.click(screen.getByRole('button', { name: 'Delete' }))

    await waitFor(() => expect(screen.getByRole('heading', { name: 'New conversation' })).toBeInTheDocument())
    expect(screen.getByText('Your conversations will appear here.')).toBeInTheDocument()
    expect(sessionDeleted).toBe(true)
  })

  it('validates that an API key is required in settings', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/health')) return jsonResponse({ status: 'ok', service: 'forge-api' })
      if (url.endsWith('/providers')) return jsonResponse({ default_model: 'ollama', providers: [] })
      throw new Error(`Unexpected request: ${url}`)
    }))

    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByRole('button', { name: 'Settings' }))
    const keyInput = screen.getByLabelText('Forge API key')
    await user.clear(keyInput)
    await user.click(screen.getByRole('button', { name: 'Continue to workspace' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('An API key is required.')
  })

  it('shows sanitized error message when streaming SSE emits error event', async () => {
    const sessionId = 'f'.repeat(32)
    const encoder = new TextEncoder()
    const errorBlock = 'event: error\r\ndata: {"error": {"code": "provider_rate_limited", "message": "Provider rate limit reached."}}\r\n\r\n'

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
      const url = String(input)
      const method = options?.method ?? 'GET'

      if (url.endsWith('/health')) return jsonResponse({ status: 'ok', service: 'forge-api' })
      if (url.endsWith('/providers')) return jsonResponse({ default_model: 'gemini', providers: [] })
      if (url.endsWith('/sessions') && method === 'GET') {
        return jsonResponse([{
          id: sessionId,
          title: 'Error stream test',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 0,
        }])
      }
      if (url.endsWith(`/sessions/${sessionId}`) && method === 'GET') {
        return jsonResponse({
          id: sessionId,
          title: 'Error stream test',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 0,
          turns: [],
          outcomes: [],
        })
      }
      if (url.endsWith('/agent/tasks/stream') && method === 'POST') {
        const stream = new ReadableStream({
          start(controller) {
            controller.enqueue(encoder.encode(errorBlock))
            controller.close()
          },
        })
        return {
          ok: true,
          status: 200,
          headers: new Headers({ 'Content-Type': 'text/event-stream' }),
          body: stream,
        } as unknown as Response
      }
      throw new Error(`Unexpected request: ${method} ${url}`)
    }))

    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByRole('button', { name: 'Settings' }))
    await user.type(screen.getByLabelText('Forge API key'), 'b'.repeat(40))
    await user.click(screen.getByRole('button', { name: 'Continue to workspace' }))

    await user.click(await screen.findByRole('button', { name: /Error stream test/ }))
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Error stream test' })).toBeInTheDocument())

    await user.click(screen.getByText('Task options'))
    await user.click(screen.getByLabelText('Stream response'))
    await user.type(screen.getByLabelText('Task prompt'), 'Trigger rate limit')
    await user.click(screen.getByRole('button', { name: 'Ask Forge' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Provider rate limit reached.')
  })

  it('cancels the stream reader when an SSE error event arrives', async () => {
    const sessionId = 'c'.repeat(32)
    const encoder = new TextEncoder()
    const errorBlock = 'event: error\ndata: {"error": {"message": "Provider failed."}}\n\n'
    const streamCancelled = vi.fn()

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
      const url = String(input)
      const method = options?.method ?? 'GET'
      const summary = {
        id: sessionId,
        title: 'Open stream test',
        created_at: '2026-11-21T00:00:00Z',
        updated_at: '2026-11-21T00:00:00Z',
        turn_count: 0,
      }

      if (url.endsWith('/health')) return jsonResponse({ status: 'ok', service: 'forge-api' })
      if (url.endsWith('/providers')) return jsonResponse({ default_model: 'gemini', providers: [] })
      if (url.endsWith('/sessions') && method === 'GET') return jsonResponse([summary])
      if (url.endsWith(`/sessions/${sessionId}`) && method === 'GET') {
        return jsonResponse({ ...summary, turns: [], outcomes: [] })
      }
      if (url.endsWith('/agent/tasks/stream') && method === 'POST') {
        // The server never closes this stream: only the client can release it.
        const stream = new ReadableStream({
          start(controller) {
            controller.enqueue(encoder.encode(errorBlock))
          },
          cancel: streamCancelled,
        })
        return { ok: true, status: 200, body: stream } as unknown as Response
      }
      throw new Error(`Unexpected request: ${method} ${url}`)
    }))

    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByRole('button', { name: 'Settings' }))
    await user.type(screen.getByLabelText('Forge API key'), 'b'.repeat(40))
    await user.click(screen.getByRole('button', { name: 'Continue to workspace' }))

    await user.click(await screen.findByRole('button', { name: /Open stream test/ }))
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Open stream test' })).toBeInTheDocument())

    await user.click(screen.getByText('Task options'))
    await user.click(screen.getByLabelText('Stream response'))
    await user.type(screen.getByLabelText('Task prompt'), 'Fail please')
    await user.click(screen.getByRole('button', { name: 'Ask Forge' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Provider failed.')
    expect(streamCancelled).toHaveBeenCalledTimes(1)
    expect(screen.getByRole('button', { name: 'Ask Forge' })).toBeEnabled()
  })

  it('removes the session it created when the first prompt fails', async () => {
    const sessionId = 'd'.repeat(32)
    const deleted: string[] = []
    const fetchMock = vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
      const url = String(input)
      const method = options?.method ?? 'GET'

      if (url.endsWith('/health')) return jsonResponse({ status: 'ok', service: 'forge-api' })
      if (url.endsWith('/providers')) return jsonResponse({ default_model: 'ollama', providers: [] })
      if (url.endsWith('/sessions') && method === 'GET') return jsonResponse([])
      if (url.endsWith('/sessions') && method === 'POST') {
        return jsonResponse({
          id: sessionId,
          title: 'Explain main.py',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 0,
        })
      }
      if (url.endsWith(`/sessions/${sessionId}`) && method === 'GET') {
        return jsonResponse({
          id: sessionId,
          title: 'Explain main.py',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 0,
          turns: [],
          outcomes: [],
        })
      }
      if (url.endsWith(`/sessions/${sessionId}`) && method === 'DELETE') {
        deleted.push(sessionId)
        return { ok: true, status: 204, json: async () => null } as Response
      }
      if (url.endsWith('/agent/tasks') && method === 'POST') {
        return jsonResponse({ error: { message: 'The model provider is unavailable.' } }, 503)
      }
      throw new Error(`Unexpected request: ${method} ${url}`)
    })
    vi.stubGlobal('fetch', fetchMock)

    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByRole('button', { name: 'Settings' }))
    await user.type(screen.getByLabelText('Forge API key'), 'b'.repeat(40))
    await user.click(screen.getByRole('button', { name: 'Continue to workspace' }))
    await waitFor(() => expect(screen.getByRole('heading', { name: 'New conversation' })).toBeInTheDocument())

    await user.type(screen.getByLabelText('Task prompt'), 'Explain main.py')
    await user.click(screen.getByRole('button', { name: 'Ask Forge' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('The model provider is unavailable.')
    expect(deleted).toEqual([sessionId])
    expect(screen.queryByRole('button', { name: /Explain main\.py/ })).not.toBeInTheDocument()
    // The prompt is kept so the user can retry it.
    expect(screen.getByLabelText('Task prompt')).toHaveValue('Explain main.py')
  })

  it('can cancel a streaming task in progress', async () => {
    const sessionId = '1'.repeat(32)

    vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, options?: RequestInit) => {
      const url = String(input)
      const method = options?.method ?? 'GET'

      if (url.endsWith('/health')) return jsonResponse({ status: 'ok', service: 'forge-api' })
      if (url.endsWith('/providers')) return jsonResponse({ default_model: 'ollama', providers: [] })
      if (url.endsWith('/sessions') && method === 'GET') {
        return jsonResponse([{
          id: sessionId,
          title: 'Cancel stream test',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 0,
        }])
      }
      if (url.endsWith(`/sessions/${sessionId}`) && method === 'GET') {
        return jsonResponse({
          id: sessionId,
          title: 'Cancel stream test',
          created_at: '2026-11-21T00:00:00Z',
          updated_at: '2026-11-21T00:00:00Z',
          turn_count: 0,
          turns: [],
          outcomes: [],
        })
      }
      if (url.endsWith('/agent/tasks/stream') && method === 'POST') {
        return new Promise<Response>((_resolve, reject) => {
          options?.signal?.addEventListener('abort', () => {
            reject(new DOMException('Aborted', 'AbortError'))
          })
        })
      }
      throw new Error(`Unexpected request: ${method} ${url}`)
    }))

    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByRole('button', { name: 'Settings' }))
    await user.type(screen.getByLabelText('Forge API key'), 'b'.repeat(40))
    await user.click(screen.getByRole('button', { name: 'Continue to workspace' }))

    await user.click(await screen.findByRole('button', { name: /Cancel stream test/ }))
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Cancel stream test' })).toBeInTheDocument())

    await user.click(screen.getByText('Task options'))
    await user.click(screen.getByLabelText('Stream response'))
    await user.type(screen.getByLabelText('Task prompt'), 'Cancel me')
    await user.click(screen.getByRole('button', { name: 'Ask Forge' }))

    await user.click(await screen.findByRole('button', { name: 'Cancel' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Task cancelled.')
  })
})
