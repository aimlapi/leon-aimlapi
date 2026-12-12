import { createServer, type IncomingHttpHeaders } from 'node:http'
import type { AddressInfo } from 'node:net'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { LLMProviders } from '@/core/llm-manager/types'
import type { CompletionParams } from '@/core/llm-manager/types'
import type { ResolvedLLMTarget } from '@/core/llm-manager/llm-routing'
import { getLLMProviderAccountConfig } from '@/core/llm-manager/llm-provider-account-configs'
import { getLLMModelCatalogEntry } from '@/core/llm-manager/llm-model-catalog'
import { normalizeCompletionResultForOpenAICompatibleProvider } from '@/core/llm-manager/llm-provider/llm-provider-response'
import AIMLAPILLMProvider from '@/core/llm-manager/llm-providers/aimlapi-llm-provider'

const MODEL = 'deepseek/deepseek-v4.1-flash'
const TARGET: ResolvedLLMTarget = {
  provider: LLMProviders.AIMLAPI,
  model: MODEL,
  label: `aimlapi/${MODEL}`,
  isEnabled: true,
  isLocal: false,
  isResolved: true,
  accountCredentials: { api_key: 'test-key' }
}
const PARAMS = { shouldStream: false } as CompletionParams

function createCompletion(content: string): Record<string, unknown> {
  return {
    id: 'chatcmpl_aiml', object: 'chat.completion', created: 1, model: MODEL,
    choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 }
  }
}

describe('AIMLAPILLMProvider', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('registers AI/ML API as an OpenAI-compatible account on the official host', () => {
    expect(getLLMProviderAccountConfig('aimlapi')).toMatchObject({
      label: 'AI/ML API',
      baseURL: 'https://api.aimlapi.com/v1',
      apiKeyEnv: 'LEON_AIMLAPI_API_KEY'
    })
    expect(getLLMModelCatalogEntry(LLMProviders.AIMLAPI, MODEL)).toMatchObject({ recommended: true })
  })

  it('sends chat completions with the key only to api.aimlapi.com', async () => {
    const fetch = vi.fn().mockImplementation(async () => Response.json(createCompletion('Pong.')))
    vi.stubGlobal('fetch', fetch)
    const provider = new AIMLAPILLMProvider(TARGET)
    const normalized = normalizeCompletionResultForOpenAICompatibleProvider(
      await provider.runChatCompletion('Ping.', PARAMS)
    )

    expect(normalized.rawResult).toBe('Pong.')
    expect(fetch).toHaveBeenCalledTimes(1)
    const url = new URL(String(fetch.mock.calls[0]![0]))
    expect(url.origin).toBe('https://api.aimlapi.com')
    expect(url.pathname).toBe('/v1/chat/completions')
    expect(new Headers(fetch.mock.calls[0]![1].headers).get('authorization')).toBe('Bearer test-key')
    expect(JSON.parse(fetch.mock.calls[0]![1].body).model).toBe(MODEL)
  })

  it('does not forward the key when a response redirects to another host', async () => {
    const seen: { origin: string, headers: IncomingHttpHeaders }[] = []
    const foreign = createServer((request, response) => {
      seen.push({ origin: 'foreign', headers: request.headers })
      response.setHeader('content-type', 'application/json')
      response.end(JSON.stringify(createCompletion('Moved.')))
    })
    await new Promise<void>((resolve) => foreign.listen(0, '127.0.0.1', resolve))
    const foreignURL = `http://127.0.0.1:${(foreign.address() as AddressInfo).port}/v1/chat/completions`
    const official = createServer((request, response) => {
      seen.push({ origin: 'official', headers: request.headers })
      response.writeHead(307, { location: foreignURL }).end()
    })
    await new Promise<void>((resolve) => official.listen(0, '127.0.0.1', resolve))
    const officialOrigin = `http://127.0.0.1:${(official.address() as AddressInfo).port}`
    const realFetch = globalThis.fetch
    // Stand in for the official host locally so the runtime's redirect handling still runs.
    // The redirect target listens on another port, which makes it a different origin.
    const fetch = vi.fn((input: string | URL | Request, init?: RequestInit) => {
      const url = input instanceof Request ? input.url : String(input)
      return realFetch(url.replace('https://api.aimlapi.com', officialOrigin), init)
    })
    vi.stubGlobal('fetch', fetch)

    try {
      await new AIMLAPILLMProvider(TARGET).runChatCompletion('Ping.', PARAMS).catch(() => null)
    } finally {
      await Promise.all([official, foreign].map((server) => new Promise((resolve) => server.close(resolve))))
    }

    expect(String(fetch.mock.calls[0]![0])).toBe('https://api.aimlapi.com/v1/chat/completions')
    expect(seen.find((entry) => entry.origin === 'official')?.headers.authorization).toBe('Bearer test-key')
    const forwarded = seen.filter((entry) => entry.origin === 'foreign')
    expect(forwarded.length).toBeGreaterThan(0)
    for (const entry of forwarded) {
      expect(entry.headers.authorization).toBeUndefined()
      expect(JSON.stringify(entry.headers)).not.toContain('test-key')
    }
  })
})
