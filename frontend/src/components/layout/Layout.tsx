import React, { useState, useEffect, useCallback } from 'react';
import { Outlet } from 'react-router-dom';
import { Sidebar } from './Sidebar';
import { Header } from './Header';
import { api } from '../../services/api';
import type { HealthStatus, OperationalMetrics } from '../../types';

export const Layout: React.FC = () => {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [metrics, setMetrics] = useState<OperationalMetrics | null>(null);
  const [isBackendConnected, setIsBackendConnected] = useState<boolean>(false);
  const [isRefreshing, setIsRefreshing] = useState<boolean>(false);

  const fetchStatus = useCallback(async () => {
    setIsRefreshing(true);
    try {
      const [h, m] = await Promise.all([
        api.getHealth(),
        api.getMetrics().catch(() => null),
      ]);
      setHealth(h);
      if (m) setMetrics(m);
      setIsBackendConnected(true);
    } catch {
      setIsBackendConnected(false);
    } finally {
      setIsRefreshing(false);
    }
  }, []);

  useEffect(() => {
    fetchStatus();
    const interval = setInterval(fetchStatus, 15000);
    return () => clearInterval(interval);
  }, [fetchStatus]);

  return (
    <div className="flex h-screen bg-cyber-bg text-cyber-text overflow-hidden">
      {/* Sidebar */}
      <Sidebar health={health} isBackendConnected={isBackendConnected} />

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        <Header
          health={health}
          metrics={metrics}
          onRefresh={fetchStatus}
          isRefreshing={isRefreshing}
        />
        <main className="flex-1 overflow-y-auto p-6 lg:p-8 space-y-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
};

