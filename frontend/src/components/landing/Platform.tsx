// Technology tiles and the reproducibility / engineering story.
import { ENGINEERING, TECH } from './content'
import { Icon } from './Icon'
import { TerminalScene } from './Illustrations'
import { SectionHeading } from './SectionHeading'

export function TechStack() {
  return (
    <section id="tech" className="scroll-mt-16 bg-white pb-24">
      <div className="mx-auto max-w-7xl px-4 sm:px-8">
        <SectionHeading
          eyebrow="Built with"
          title="Proven open-source tools, end to end"
          lead="Data science and software engineering in one typed, tested code base."
        />
        <div className="mt-14 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {TECH.map((t) => (
            <div
              key={t.title}
              className="relative flex h-44 flex-col justify-end overflow-hidden rounded-2xl bg-gradient-to-br from-indigo-950 via-indigo-900 to-indigo-700 p-6 text-white"
            >
              <span aria-hidden className="absolute -top-10 -right-10 h-40 w-40 rounded-full bg-indigo-400/25 blur-2xl" />
              <span className="absolute top-6 right-6 flex h-14 w-14 items-center justify-center rounded-2xl bg-white/10 ring-1 ring-white/20">
                <Icon name={t.icon} className="h-7 w-7 text-indigo-200" />
              </span>
              <h3 className="text-lg font-semibold">{t.title}</h3>
              <p className="mt-1 text-sm text-indigo-200">{t.tools}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}

export function Engineering() {
  return (
    <section className="bg-slate-50 py-24">
      <div className="mx-auto grid max-w-7xl items-center gap-12 px-4 sm:px-8 lg:grid-cols-2">
        <div>
          <p className="text-sm font-semibold tracking-[0.2em] text-indigo-600 uppercase">Reproducible by design</p>
          <h2 className="mt-3 text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl">Every number, one command away</h2>
          <p className="mt-4 text-lg text-slate-600">
            The results are not a one-off notebook. The whole pipeline is code that anyone can run again and get the
            same answer.
          </p>
          <ul className="mt-8 space-y-4">
            {ENGINEERING.map((item) => (
              <li key={item} className="flex items-start gap-3 text-slate-700">
                <Icon name="checkCircle" className="mt-0.5 h-5 w-5 shrink-0 text-indigo-500" />
                {item}
              </li>
            ))}
          </ul>
        </div>
        <div className="overflow-hidden rounded-2xl shadow-2xl ring-1 shadow-indigo-300/40 ring-slate-900/10">
          <TerminalScene />
        </div>
      </div>
    </section>
  )
}
