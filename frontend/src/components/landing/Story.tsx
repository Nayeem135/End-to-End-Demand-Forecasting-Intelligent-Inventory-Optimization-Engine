// "How it works" steps and the alternating feature rows.
import type { ComponentType } from 'react'
import { Link } from 'react-router-dom'

import { FEATURES, STEPS, type Feature } from './content'
import { Icon } from './Icon'
import { ForecastScene, InventoryScene, ModelsScene, SimulationScene, WhatIfScene } from './Illustrations'
import { SectionHeading } from './SectionHeading'

const SCENES: ComponentType[] = [ForecastScene, InventoryScene, SimulationScene, WhatIfScene, ModelsScene]

const number = (i: number) => String(i + 1).padStart(2, '0')

export function HowItWorks() {
  return (
    <section id="how-it-works" className="scroll-mt-16 bg-white py-24">
      <div className="mx-auto max-w-7xl px-4 sm:px-8">
        <SectionHeading
          eyebrow="How it works"
          title="From raw sales to a better order"
          lead="Four steps, run end to end by one command."
        />
        <ol className="mt-16 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map((step, i) => (
            <li
              key={step.title}
              className="group relative rounded-2xl border border-slate-200 bg-white p-6 transition hover:-translate-y-1 hover:border-indigo-200 hover:shadow-lg hover:shadow-indigo-100"
            >
              <div className="flex items-start justify-between">
                <span className="flex h-12 w-12 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-indigo-700 text-white shadow-md shadow-indigo-200">
                  <Icon name={step.icon} className="h-6 w-6" />
                </span>
                <span className="font-mono text-sm font-semibold text-indigo-300">{number(i)}</span>
              </div>
              <h3 className="mt-6 text-lg font-semibold text-slate-900">{step.title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-600">{step.text}</p>
            </li>
          ))}
        </ol>
      </div>
    </section>
  )
}

function FeatureRow({ feature, index }: { feature: Feature; index: number }) {
  const Scene = SCENES[index % SCENES.length]!
  const flip = index % 2 === 1
  return (
    <article className="relative grid items-center gap-10 lg:grid-cols-2 lg:gap-24">
      <span
        aria-hidden
        className="absolute top-1/2 left-1/2 hidden h-11 w-11 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-indigo-200 bg-white text-sm font-semibold text-indigo-500 lg:flex"
      >
        {index + 1}
      </span>
      <div className={`overflow-hidden rounded-2xl shadow-xl ring-1 shadow-indigo-200/60 ring-slate-900/5 ${flip ? 'lg:order-2' : ''}`}>
        <Scene />
      </div>
      <div className={flip ? 'lg:order-1' : ''}>
        <p className="font-mono text-sm font-semibold text-indigo-400">
          {number(index)} · {feature.eyebrow}
        </p>
        <h3 className="mt-2 text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">{feature.title}</h3>
        <p className="mt-3 text-lg text-slate-600">{feature.lead}</p>
        <div className="mt-6 grid gap-6 sm:grid-cols-2">
          {feature.points.map((point) => (
            <div key={point.title}>
              <p className="flex items-center gap-2 font-semibold text-slate-900">
                <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-50 text-indigo-600">
                  <Icon name={point.icon} className="h-4 w-4" />
                </span>
                {point.title}
              </p>
              <p className="mt-2 text-sm leading-relaxed text-slate-600">{point.text}</p>
            </div>
          ))}
        </div>
        <ul className="mt-6 space-y-2.5">
          {feature.checks.map((check) => (
            <li key={check} className="flex items-start gap-2.5 text-slate-700">
              <Icon name="checkCircle" className="mt-0.5 h-5 w-5 shrink-0 text-indigo-500" />
              {check}
            </li>
          ))}
        </ul>
        <Link
          to={feature.cta.href}
          className="mt-8 inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-500"
        >
          {feature.cta.label} <Icon name="arrow" className="h-4 w-4" />
        </Link>
      </div>
    </article>
  )
}

export function Features() {
  return (
    <section id="features" className="scroll-mt-16 bg-slate-50 py-24">
      <div className="mx-auto max-w-7xl px-4 sm:px-8">
        <SectionHeading
          eyebrow="Features"
          title="Everything from forecast to order, in one place"
          lead="Each part of the dashboard answers one question a planner asks."
        />
        <div className="relative mt-20 space-y-24">
          <div aria-hidden className="absolute top-0 bottom-0 left-1/2 hidden w-px bg-indigo-100 lg:block" />
          {FEATURES.map((feature, i) => (
            <FeatureRow key={feature.title} feature={feature} index={i} />
          ))}
        </div>
      </div>
    </section>
  )
}
