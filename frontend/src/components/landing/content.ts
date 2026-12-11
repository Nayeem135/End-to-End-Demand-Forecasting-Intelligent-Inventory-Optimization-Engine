// Text of the public landing page, kept apart from layout so it is easy to review.
import type { IconName } from './Icon'

export interface NavItem {
  href: string
  label: string
}

export const SECTION_LINKS: NavItem[] = [
  { href: '#how-it-works', label: 'How it works' },
  { href: '#features', label: 'Features' },
  { href: '#results', label: 'Results' },
  { href: '#benefits', label: 'Benefits' },
  { href: '#faq', label: 'FAQ' },
]

export const DASHBOARD_LINKS: NavItem[] = [
  // Signed out, a dashboard address shows the sign-in page first; '/overview' then redirects to '/'.
  { href: '/overview', label: 'Overview' },
  { href: '/forecasts', label: 'Forecasts' },
  { href: '/inventory', label: 'Inventory' },
  { href: '/what-if', label: 'What-if' },
  { href: '/models', label: 'Models' },
]

export const REPO_URL = 'https://github.com/Nayeem135/End-to-End-Demand-Forecasting-Intelligent-Inventory-Optimization-Engine'

export const HERO_STATS = [
  { value: '28', label: 'day forecast horizon' },
  { value: '7', label: 'forecasting models compared' },
  { value: 'P10 · P50 · P90', label: 'demand quantiles per day' },
]

export interface Step {
  icon: IconName
  title: string
  text: string
}

export const STEPS: Step[] = [
  {
    icon: 'database',
    title: 'Ingest & validate',
    text: 'Walmart M5 sales, prices and calendar are reshaped to one tidy table and checked against a strict schema.',
  },
  {
    icon: 'trend',
    title: 'Forecast with uncertainty',
    text: 'Seven models are backtested on rolling origins. The best one forecasts every SKU-store with a P10–P90 range.',
  },
  {
    icon: 'boxes',
    title: 'Optimise stock',
    text: 'Forecast error sets safety stock, reorder point and order quantity separately for each item in each store.',
  },
  {
    icon: 'scale',
    title: 'Prove the value',
    text: 'Policies are replayed day by day on demand no model ever saw, and their costs and fill rates compared.',
  },
]

export interface Feature {
  eyebrow: string
  title: string
  lead: string
  points: { icon: IconName; title: string; text: string }[]
  checks: string[]
  cta: NavItem
}

export const FEATURES: Feature[] = [
  {
    eyebrow: 'Forecasts',
    title: 'Demand forecasts you can trust',
    lead: 'Not just one number per day, but a range that says how sure the model is.',
    points: [
      {
        icon: 'layers',
        title: 'Seven models, one contract',
        text: 'Naive, seasonal naive, moving average, Croston, TSB, ETS and a global LightGBM all answer the same way, so they compete fairly.',
      },
      {
        icon: 'shield',
        title: 'Honest intervals',
        text: 'P10 and P90 bands are conformally calibrated, and their real coverage is measured on held-out data.',
      },
    ],
    checks: [
      'Rolling-origin backtest: 3 validation folds, then 3 test windows',
      'The champion is chosen on validation only, never on the test period',
      'An interactive chart for every SKU-store with its uncertainty band',
    ],
    cta: { href: '/forecasts', label: 'Open forecasts' },
  },
  {
    eyebrow: 'Inventory',
    title: 'A stock decision for every item in every store',
    lead: 'Forecasts become the three numbers a planner actually needs.',
    points: [
      {
        icon: 'shield',
        title: 'Safety stock from measured error',
        text: 'Each series gets its own buffer from its own forecast bias and spread over the lead time, at the target service level.',
      },
      {
        icon: 'wallet',
        title: 'Order sizes that balance cost',
        text: 'The economic order quantity weighs ordering cost against holding cost for each item.',
      },
    ],
    checks: [
      'Reorder point = forecast over the protection period + bias + z·σ',
      'Replenishment rules (s, Q), (s, S) or (R, S)',
      'A fixed service level or a per-item newsvendor target',
    ],
    cta: { href: '/inventory', label: 'Open inventory' },
  },
  {
    eyebrow: 'Simulation',
    title: 'Proof, not promises',
    lead: 'Every policy is played out day by day on real demand it never saw.',
    points: [
      {
        icon: 'scale',
        title: 'A fair contest',
        text: 'Rule of thumb, moving average + safety stock and the forecast-driven policy face the same demand, costs and starting stock.',
      },
      {
        icon: 'sparkle',
        title: 'Robust to late suppliers',
        text: 'A Monte Carlo study repeats the test with random lead times to check that the saving holds.',
      },
    ],
    checks: [
      'No look-ahead: each day uses only forecasts issued before it',
      'Cost split into holding, ordering and lost sales',
      'Cost against fill rate across target service levels',
    ],
    cta: { href: '/overview', label: 'Open the results' },
  },
  {
    eyebrow: 'What-if',
    title: 'Ask “what if?” and get an answer',
    lead: 'Change the business assumptions and the simulation runs again straight away.',
    points: [
      {
        icon: 'sliders',
        title: 'Your assumptions',
        text: 'Lead time, service level, holding, ordering and stock-out costs are all sliders.',
      },
      {
        icon: 'checkCircle',
        title: 'Matches the pipeline exactly',
        text: 'At the default settings the what-if reproduces the stored pipeline results exactly, and an integration test checks it.',
      },
    ],
    checks: [
      'See how cost and fill rate respond to each change',
      'Compare all three policies under the new assumptions',
      'Available to every signed-in analyst',
    ],
    cta: { href: '/what-if', label: 'Try a what-if' },
  },
  {
    eyebrow: 'Models',
    title: 'See which model wins, and why',
    lead: 'A leaderboard ranks the models; SHAP explains the champion.',
    points: [
      {
        icon: 'trophy',
        title: 'Leaderboard',
        text: 'WRMSSE (the official M5 metric), MAE, RMSE, bias, WAPE, pinball loss and interval coverage, overall and per demand class.',
      },
      {
        icon: 'sparkle',
        title: 'Explainable AI',
        text: 'SHAP values show which features (recent sales, price, weekday, events) drive the LightGBM forecasts.',
      },
    ],
    checks: [
      'Every run, parameter and metric is tracked in MLflow',
      'Hyper-parameters tuned with Optuna on validation data only',
      'Error broken down for smooth, erratic, intermittent and lumpy demand',
    ],
    cta: { href: '/models', label: 'Compare models' },
  },
]

export const WITHOUT = [
  'Min/max levels set once by gut feeling and rarely revisited',
  'The same safety stock for fast and slow sellers',
  'Empty shelves around holidays and promotions',
  'Cash tied up in slow-moving stock',
  'No idea how uncertain next month’s demand is',
  'Decisions nobody can explain or audit',
]

export const WITH = [
  'A daily forecast for every SKU-store, with its range',
  'Safety stock sized from each item’s own forecast error',
  'Weekday, event, SNAP and price effects learned from history',
  'Order sizes balanced against holding and ordering cost',
  'Savings measured on unseen data before anything changes',
  'Every number traceable to a run, a model and its features',
]

export interface Audience {
  icon: IconName
  title: string
  text: string
}

export const AUDIENCES: Audience[] = [
  {
    icon: 'store',
    title: 'Inventory planners',
    text: 'A reorder point and order quantity for every item, with the reasoning behind them.',
  },
  {
    icon: 'wallet',
    title: 'Finance',
    text: 'A cost comparison split into holding, ordering and lost sales, measured rather than estimated.',
  },
  {
    icon: 'users',
    title: 'Store managers',
    text: 'Fewer empty shelves on busy days, and less dead stock in the back room.',
  },
  {
    icon: 'chart',
    title: 'Data teams',
    text: 'A tested, typed and tracked pipeline that can be retrained from one endpoint.',
  },
]

export interface TechGroup {
  icon: IconName
  title: string
  tools: string
}

export const TECH: TechGroup[] = [
  { icon: 'database', title: 'Data', tools: 'pandas · pyarrow · pandera' },
  { icon: 'trend', title: 'Forecasting', tools: 'statsforecast · LightGBM' },
  { icon: 'sparkle', title: 'Explain & track', tools: 'SHAP · MLflow · Optuna' },
  { icon: 'server', title: 'Backend', tools: 'FastAPI · PostgreSQL / Neon · SQLAlchemy' },
  { icon: 'chart', title: 'Dashboard', tools: 'React · TypeScript · Recharts' },
  { icon: 'code', title: 'Delivery', tools: 'Docker · GitHub Actions · pytest' },
]

export const ENGINEERING = [
  'One command runs everything: ingest → forecast → optimise → simulate',
  'Fixed seeds: the same configuration gives the same numbers',
  'Strict typing and hundreds of automated tests, run by CI on every push',
  'Analyst and admin roles, optional email sign-up with Neon Auth, background retraining',
]

export const FAQ = [
  {
    q: 'What data does it use?',
    a: 'The public M5 Forecasting dataset from Walmart: daily unit sales, selling prices and a calendar of events and SNAP days. By default it uses the 4 California stores and 500 items, sampled reproducibly across categories.',
  },
  {
    q: 'How is the cost saving measured?',
    a: 'The last 84 days are held back. Three policies are replayed day by day on that real demand with identical costs and starting stock, and the forecast-driven policy is compared with a rule-of-thumb min/max baseline.',
  },
  {
    q: 'Could the forecasts be cheating by seeing the future?',
    a: 'No. Lag features never reach closer than the 28-day horizon, automated tests change future sales and check the features do not move, and the simulation only uses forecasts issued before each day.',
  },
  {
    q: 'What do the P10 and P90 bands mean?',
    a: 'On about 80 % of days, actual demand should fall between them. The bands are calibrated on recent history, and their real coverage is reported on the Models page.',
  },
  {
    q: 'Who can do what?',
    a: 'Analysts read every result and run what-if scenarios; when email sign-up is on, anyone can become one by creating an account with their email (Neon Auth). Admins can also create accounts and retrain the whole pipeline as a background job.',
  },
  {
    q: 'How do I reproduce the results?',
    a: 'Run “make train” (or “demand-engine run-all”). It rebuilds every forecast, decision and simulation from the raw data with the same seed, so the numbers come out the same.',
  },
]
