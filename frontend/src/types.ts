export type HealthStatus = 'checking' | 'online' | 'offline'

export type Provider = {
  name: 'ollama' | 'gemini' | 'openrouter'
  kind: 'local' | 'cloud'
  configured: boolean
}
