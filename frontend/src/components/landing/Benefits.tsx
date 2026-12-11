// Before/after comparison and who the project helps.
import { AUDIENCES, WITH, WITHOUT } from './content'
import { Icon } from './Icon'
import { Brand, SectionHeading } from './SectionHeading'

export function BeforeAfter() {
  return (
    <section id="benefits" className="scroll-mt-16 bg-indigo-50/60 py-24">
      <div className="mx-auto max-w-6xl px-4 sm:px-8">
        <SectionHeading
          eyebrow="Why it matters"
          title="Inventory planning, before and after"
          lead="What changes when every order is backed by a forecast and its uncertainty."
        />
        <div className="mt-14 grid gap-6 lg:grid-cols-2">
          <div className="rounded-2xl border border-slate-200 bg-white p-8">
            <h3 className="text-lg font-semibold text-slate-500">Without forecasting</h3>
            <ul className="mt-6 space-y-4">
              {WITHOUT.map((item) => (
                <li key={item} className="flex items-start gap-3 text-slate-600">
                  <Icon name="cross" className="mt-0.5 h-5 w-5 shrink-0 text-rose-500" />
                  {item}
                </li>
              ))}
            </ul>
          </div>
          <div className="rounded-2xl bg-gradient-to-br from-indigo-600 to-indigo-900 p-8 text-white shadow-xl shadow-indigo-300/50">
            <h3 className="flex items-center gap-3 text-lg font-semibold">
              With <Brand dark />
            </h3>
            <ul className="mt-6 space-y-4">
              {WITH.map((item) => (
                <li key={item} className="flex items-start gap-3 text-indigo-50">
                  <Icon name="checkCircle" className="mt-0.5 h-5 w-5 shrink-0 text-emerald-300" />
                  {item}
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </section>
  )
}

export function Audiences() {
  return (
    <section className="bg-white py-24">
      <div className="mx-auto max-w-7xl px-4 sm:px-8">
        <SectionHeading
          eyebrow="Who it helps"
          title="One engine, a benefit for every team"
          lead="The same run answers questions from the shop floor to the finance office."
        />
        <div className="mt-14 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
          {AUDIENCES.map((a) => (
            <div key={a.title} className="rounded-2xl border border-slate-200 p-6 transition hover:border-indigo-200 hover:shadow-lg hover:shadow-indigo-100">
              <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
                <Icon name={a.icon} className="h-5 w-5" />
              </span>
              <h3 className="mt-5 font-semibold text-slate-900">{a.title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-600">{a.text}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}
