import React, { Suspense, lazy } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { Layout } from './components/layout/Layout';

// Route-level code splitting
const Overview = lazy(() => import('./pages/Overview').then(m => ({ default: m.Overview })));
const Dataset = lazy(() => import('./pages/Dataset').then(m => ({ default: m.Dataset })));
const ResearchResults = lazy(() => import('./pages/ResearchResults').then(m => ({ default: m.ResearchResults })));
const ModelComparison = lazy(() => import('./pages/ModelComparison').then(m => ({ default: m.ModelComparison })));
const AblationStudy = lazy(() => import('./pages/AblationStudy').then(m => ({ default: m.AblationStudy })));
const AttackDetection = lazy(() => import('./pages/AttackDetection').then(m => ({ default: m.AttackDetection })));
const ModelInformation = lazy(() => import('./pages/ModelInformation').then(m => ({ default: m.ModelInformation })));
const ExperimentReports = lazy(() => import('./pages/ExperimentReports').then(m => ({ default: m.ExperimentReports })));

const PageLoader: React.FC = () => (
  <div className="flex flex-col items-center justify-center min-h-[400px] space-y-3">
    <div className="w-10 h-10 border-2 border-cyan-500/20 border-t-cyan-400 rounded-full animate-spin" />
    <span className="text-xs font-mono text-cyber-muted">Loading research module...</span>
  </div>
);

export const App: React.FC = () => {
  // Support both root serving and /ui base path when hosted behind FastAPI
  const basename = typeof window !== 'undefined' && window.location.pathname.startsWith('/ui') ? '/ui' : '/';

  return (
    <BrowserRouter basename={basename}>
      <Routes>
        <Route path="/" element={<Layout />}>
          <Route
            index
            element={
              <Suspense fallback={<PageLoader />}>
                <Overview />
              </Suspense>
            }
          />
          <Route
            path="dataset"
            element={
              <Suspense fallback={<PageLoader />}>
                <Dataset />
              </Suspense>
            }
          />
          <Route
            path="research-results"
            element={
              <Suspense fallback={<PageLoader />}>
                <ResearchResults />
              </Suspense>
            }
          />
          <Route
            path="model-comparison"
            element={
              <Suspense fallback={<PageLoader />}>
                <ModelComparison />
              </Suspense>
            }
          />
          <Route
            path="ablation-study"
            element={
              <Suspense fallback={<PageLoader />}>
                <AblationStudy />
              </Suspense>
            }
          />
          <Route
            path="attack-detection"
            element={
              <Suspense fallback={<PageLoader />}>
                <AttackDetection />
              </Suspense>
            }
          />
          <Route
            path="model-information"
            element={
              <Suspense fallback={<PageLoader />}>
                <ModelInformation />
              </Suspense>
            }
          />
          <Route
            path="experiment-reports"
            element={
              <Suspense fallback={<PageLoader />}>
                <ExperimentReports />
              </Suspense>
            }
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
};

export default App;
