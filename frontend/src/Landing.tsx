import { useEffect, useRef, useState } from 'react'
import type { CSSProperties, RefObject } from 'react'

import type { HealthStatus, Provider } from './types'

const providerLabels: Record<Provider['name'], string> = {
  ollama: 'Ollama',
  gemini: 'Google Gemini',
  openrouter: 'OpenRouter',
}

const tickerQuestions = [
  'What breaks if I rename UserService?',
  'Why does this test only fail on CI?',
  'Where is the auth token actually checked?',
  'Explain this module like I start on Monday.',
  'Which files touch the payments table?',
  'Is this function still used anywhere?',
  'What would a safe first refactor look like?',
]

const demoQuestion = 'Where should I validate a new user’s email?'
const demoReads = [
  { path: 'api/routes/users.py', note: 'POST /users' },
  { path: 'services/accounts.py', note: 'create_user()' },
  { path: 'models/user.py', note: 'User schema' },
  { path: 'tests/test_accounts.py', note: '3 related tests' },
]

// Demo timeline, in ticks of TICK_MS.
const TICK_MS = 55
const QUESTION_END = demoQuestion.length + 8
const READ_STEP = 9
const READS_END = QUESTION_END + demoReads.length * READ_STEP + 6
const DIFF_AT = READS_END + 18
const LOOP_AT = DIFF_AT + 85

function prefersReducedMotion() {
  return typeof window.matchMedia === 'function'
    && window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

/** A looping, scripted Forge session. Shows its final frame when motion is reduced or unavailable. */
function HeroDemo() {
  const frame = useRef<HTMLElement | null>(null)
  const [tick, setTick] = useState(DIFF_AT)
  const [playing, setPlaying] = useState(false)
  const started = useRef(false)

  useEffect(() => {
    const element = frame.current
    if (!element || typeof IntersectionObserver === 'undefined' || prefersReducedMotion()) return

    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting && !started.current) {
        started.current = true
        setTick(0)
      }
      setPlaying(entry.isIntersecting)
    }, { threshold: 0.25 })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    if (!playing) return
    const id = window.setInterval(() => setTick((current) => (current + 1) % LOOP_AT), TICK_MS)
    return () => window.clearInterval(id)
  }, [playing])

  const typed = demoQuestion.slice(0, Math.min(tick, demoQuestion.length))
  const typing = tick < QUESTION_END
  const readsShown = tick < QUESTION_END
    ? 0
    : Math.min(demoReads.length, Math.floor((tick - QUESTION_END) / READ_STEP) + 1)
  const reading = tick >= QUESTION_END && tick < READS_END

  return (
    <figure
      className="demo"
      ref={frame}
      aria-label="Example session: Forge reads four files from a repository, answers the question, and proposes a three-line edit that waits for your approval."
    >
      <div className="demo-chrome" aria-hidden="true">
        <span className="demo-dots"><i /><i /><i /></span>
        <span className="demo-title">~/acme-api — forge</span>
        <span className="demo-mode">read-only</span>
      </div>
      <div className="demo-body" aria-hidden="true">
        <div className="demo-ask">
          <span className="demo-prompt">you ›</span>
          {typed}
          {typing && <span className="caret" />}
        </div>

        {readsShown > 0 && (
          <div className="demo-reads">
            <div className="demo-meta">{reading ? 'Reading the repository…' : `Read ${demoReads.length} files`}</div>
            {demoReads.slice(0, readsShown).map((read, index) => {
              const active = reading && index === readsShown - 1
              return (
                <div className={`demo-read ${active ? 'is-active' : ''}`} key={read.path}>
                  <span className="mark">{active ? '◌' : '✓'}</span>
                  <span className="path">{read.path}</span>
                  <span className="note">{read.note}</span>
                </div>
              )
            })}
          </div>
        )}

        {tick >= READS_END && (
          <div className="demo-answer">
            <span className="demo-prompt">forge ›</span>
            Put it in <code>create_user()</code> in <code>services/accounts.py</code>. The route
            stays thin, and <code>test_accounts.py</code> already exercises that path.
          </div>
        )}

        {tick >= DIFF_AT && (
          <div className="demo-diff">
            <div className="demo-diff-head"><span>services/accounts.py</span><span className="plus">+2 −0</span></div>
            <pre>
              <span className="ctx">  def create_user(data: NewUser) -&gt; User:</span>
              <span className="add">+     if not is_valid_email(data.email):</span>
              <span className="add">+         raise ValidationError("email")</span>
              <span className="ctx">      user = User(**data.dict())</span>
            </pre>
            <div className="demo-approve">
              <span className="demo-btn">Approve edit</span>
              <span className="demo-btn ghost">Not yet</span>
              <span className="demo-wait">waiting on you</span>
            </div>
          </div>
        )}
      </div>
    </figure>
  )
}

/** Fades sections in as they scroll into view; everything stays visible without IntersectionObserver. */
function useReveal(root: RefObject<HTMLElement | null>) {
  useEffect(() => {
    const container = root.current
    if (!container) return
    const targets = Array.from(container.querySelectorAll<HTMLElement>('.reveal'))

    if (typeof IntersectionObserver === 'undefined' || prefersReducedMotion()) {
      targets.forEach((target) => target.classList.add('is-visible'))
      return
    }

    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue
        entry.target.classList.add('is-visible')
        observer.unobserve(entry.target)
      }
    }, { threshold: 0.15, rootMargin: '0px 0px -40px 0px' })
    targets.forEach((target) => observer.observe(target))
    return () => observer.disconnect()
  }, [root])
}

type LandingProps = {
  apiKey: string
  health: HealthStatus
  error: string | null
  providers: Provider[]
  defaultModel: string
  onStart: () => void
}

export function Landing({ apiKey, health, error, providers, defaultModel, onStart }: LandingProps) {
  const root = useRef<HTMLDivElement | null>(null)
  useReveal(root)

  const startLabel = apiKey ? 'Open your workspace' : 'Get started'
  const delay = (seconds: number) => ({ '--d': `${seconds}s` }) as CSSProperties

  return (
    <div className="public-home" ref={root}>
      <section className="hero">
        <div className="hero-copy">
          <p className="kicker"><span className="kicker-dot" /> A local-first coding agent</p>
          <h1>
            <span className="line"><span>Know the code</span></span>
            <span className="line"><span>before you</span></span>
            <span className="line"><span><em className="scribble">touch
              <svg viewBox="0 0 200 18" preserveAspectRatio="none" aria-hidden="true"><path pathLength={1} d="M4 13 C 46 5, 120 3, 196 10" /></svg>
            </em> it.</span></span>
          </h1>
          <p className="lede">
            Forge reads your repository before it answers, shows you the context it worked
            from, and waits for your go-ahead before anything changes. Run it on Ollama on your
            own machine, or on Gemini or OpenRouter.
          </p>
          <div className="hero-actions">
            <button className="btn btn-primary" type="button" onClick={onStart}>
              {startLabel} <span className="arrow" aria-hidden="true">→</span>
            </button>
            <a className="btn btn-ghost" href="https://github.com/Rufidatul726/forge">Read the source</a>
          </div>
        </div>
        <HeroDemo />
      </section>

      <div className="ticker" aria-label="Questions developers ask Forge">
        <div className="ticker-track">
          {[...tickerQuestions, ...tickerQuestions].map((question, index) => (
            <span className="ticker-item" key={`${question}-${index}`} aria-hidden={index >= tickerQuestions.length ? 'true' : undefined}>
              {question}
            </span>
          ))}
        </div>
      </div>

      <section className="principles">
        <div className="principles-intro reveal">
          <p className="kicker">How it behaves</p>
          <h2>Sharp tools, <em>careful</em> hands.</h2>
          <p>
            Forge is built for the moment before a change, when you need to understand what’s
            already there and decide what to do next.
          </p>
        </div>
        <div className="ledger reveal" style={delay(0.12)}>
          <div className="ledger-col">
            <h3><span className="badge yes" aria-hidden="true">✓</span> Forge will</h3>
            <ul>
              <li>Read your repository before it answers</li>
              <li>Show you the context it worked from</li>
              <li>Run on the model you choose, local or cloud</li>
            </ul>
          </div>
          <div className="ledger-col">
            <h3><span className="badge no" aria-hidden="true">✕</span> Forge won’t</h3>
            <ul>
              <li>Write a file or run a command without your OK</li>
              <li>Send code to a provider you didn’t set up</li>
              <li>Guess at code it hasn’t read</li>
            </ul>
          </div>
        </div>
      </section>

      <section className="steps">
        <div className="steps-inner">
          <p className="kicker reveal">Three steps, no ceremony</p>
          <p className="steps-sentence">
            <span className="reveal" style={delay(0)}><sup>1</sup>Connect a provider. </span>
            <span className="reveal" style={delay(0.12)}><sup>2</sup>Ask a real question. </span>
            <span className="reveal" style={delay(0.24)}><sup>3</sup>Approve what changes.</span>
          </p>
          <button className="btn btn-dark reveal" style={delay(0.36)} type="button" onClick={onStart}>
            Start with your code <span className="arrow" aria-hidden="true">→</span>
          </button>
        </div>
      </section>

      <section className="bench reveal" aria-label="Service status">
        <div className="bench-head">
          <h2>Your workbench</h2>
          <span>Live from your Forge API</span>
        </div>
        <div className="bench-grid">
          <div className="bench-cell">
            <div className="bench-label">Forge API</div>
            <div className="bench-value">
              <span className={`signal ${health}`} />
              {health === 'online' ? 'Connected' : health === 'checking' ? 'Checking connection' : 'Not connected'}
            </div>
            {error
              ? <p className="bench-note bench-error" role="status">{error}</p>
              : <p className="bench-note">{health === 'offline' ? 'Start the backend to connect.' : 'Services are responding.'}</p>}
          </div>
          <div className="bench-cell">
            <div className="bench-label">Default model</div>
            <div className="bench-value">{defaultModel}</div>
            <p className="bench-note">Set with <code>DEFAULT_MODEL</code>.</p>
          </div>
          <div className="bench-cell">
            <div className="bench-label">Providers</div>
            {providers.length > 0 ? (
              <div className="chips">
                {providers.map((provider) => (
                  <span className={`chip ${provider.configured ? 'on' : ''}`} key={provider.name}>
                    <span className={`signal ${provider.configured ? 'online' : ''}`} />
                    {providerLabels[provider.name]}
                    <small>{provider.kind}{provider.configured ? '' : ' · not set up'}</small>
                  </span>
                ))}
              </div>
            ) : (
              <p className="bench-note">
                {health === 'offline' ? 'Start the backend to load providers.' : 'Loading provider status…'}
              </p>
            )}
          </div>
        </div>
      </section>

      <footer className="public-footer">
        <span>Forge v0.1.0 · in early development</span>
        <span className="footer-links">
          <a href="http://127.0.0.1:8000/docs">API docs</a>
          <a href="https://github.com/Rufidatul726/forge">Source</a>
        </span>
      </footer>
    </div>
  )
}
