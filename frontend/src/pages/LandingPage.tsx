import { Audiences, BeforeAfter } from '../components/landing/Benefits'
import { CallToAction, Faq, Footer } from '../components/landing/Closing'
import { Hero } from '../components/landing/Hero'
import { LandingNav } from '../components/landing/LandingNav'
import { Engineering, TechStack } from '../components/landing/Platform'
import { ResultsPreview } from '../components/landing/ResultsPreview'
import { Features, HowItWorks } from '../components/landing/Story'

/** Public front page: explains the project to a first-time visitor and hosts the sign-in form. */
export function LandingPage() {
  return (
    <div className="min-h-full bg-white">
      <LandingNav />
      <main>
        <Hero />
        <HowItWorks />
        <Features />
        <ResultsPreview />
        <BeforeAfter />
        <Audiences />
        <TechStack />
        <Engineering />
        <Faq />
        <CallToAction />
      </main>
      <Footer />
    </div>
  )
}
