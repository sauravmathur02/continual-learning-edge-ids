import React, { useState } from 'react';
import { Card } from '../components/common/Card';
import { StatCard } from '../components/common/StatCard';
import {
  Database,
  FileCheck,
  Layers,
  ShieldCheck,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
} from 'recharts';
import classDistData from '../data/class_distribution.json';

const COLORS = ['#10b981', '#ef4444', '#f59e0b', '#f97316', '#a855f7', '#06b6d4'];

export const Dataset: React.FC = () => {
  const [selectedSetting, setSelectedSetting] = useState<'without_destination_port' | 'with_destination_port'>(
    'without_destination_port'
  );

  const filteredDist = classDistData.filter((r) => r.Setting === selectedSetting);

  const chartData = filteredDist.map((r) => ({
    name: r.Class,
    Total: parseInt(r.Total_Pool),
    Train: parseInt(r.Global_Train),
    Val: parseInt(r.Global_Val),
    Test: parseInt(r.Global_Test),
  }));

  const pieData = filteredDist.map((r) => ({
    name: r.Class,
    value: parseInt(r.Total_Pool),
  }));

  return (
    <div className="space-y-8 max-w-7xl mx-auto">
      {/* Page Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-cyber-border pb-5">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight flex items-center gap-2">
            <Database className="w-6 h-6 text-cyan-400" />
            CIC-IDS2017 Dataset Provenance & Partitioning
          </h1>
          <p className="text-xs text-cyber-muted mt-1">
            Exemplar-free benchmark validation: 1,629,225 real network flows with zero-leakage hash grouping.
          </p>
        </div>
        <div className="flex items-center gap-2 bg-cyber-card p-1 rounded-lg border border-cyber-border">
          <button
            onClick={() => setSelectedSetting('without_destination_port')}
            className={`px-3 py-1.5 rounded-md text-xs font-mono transition-all ${
              selectedSetting === 'without_destination_port'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 font-semibold'
                : 'text-cyber-muted hover:text-white'
            }`}
          >
            76 Features (No Port)
          </button>
          <button
            onClick={() => setSelectedSetting('with_destination_port')}
            className={`px-3 py-1.5 rounded-md text-xs font-mono transition-all ${
              selectedSetting === 'with_destination_port'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 font-semibold'
                : 'text-cyber-muted hover:text-white'
            }`}
          >
            77 Features (With Port)
          </button>
        </div>
      </div>

      {/* Partition Stat Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Total Benchmark Pool"
          value="1,629,225"
          subtitle="4 PCAP CSV Sources"
          icon={<Database className="w-4 h-4" />}
          badge="100.0%"
          badgeColor="cyan"
        />
        <StatCard
          title="Global Train Partition"
          value="1,131,592"
          subtitle="69.46% of Pool"
          icon={<Layers className="w-4 h-4" />}
          badge="DISJOINT TASKS"
          badgeColor="emerald"
        />
        <StatCard
          title="Global Validation Partition"
          value="249,212"
          subtitle="15.30% of Pool"
          icon={<FileCheck className="w-4 h-4" />}
          badge="LAMBDA SWEEP"
          badgeColor="amber"
        />
        <StatCard
          title="Global Test Partition"
          value="248,421"
          subtitle="15.25% of Pool"
          icon={<ShieldCheck className="w-4 h-4" />}
          badge="FINAL EVAL"
          badgeColor="purple"
        />
      </div>

      {/* Duplicate Policy and Zero Leakage Alert */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card title="Zero-Leakage Hash Grouping Methodology">
          <div className="space-y-3 text-xs text-gray-300 leading-relaxed">
            <p>
              Network flows with identical model features frequently appear in intrusion datasets due to repeated
              scanning packets or periodic keepalive telemetry.
            </p>
            <div className="p-3 bg-cyber-bg border border-cyan-500/20 rounded-lg space-y-1 font-mono text-[11px]">
              <div className="flex justify-between text-cyber-muted">
                <span>Row-Level Group Hashing:</span>
                <span className="text-cyan-400">pandas-generated 64-bit (hash_pandas_object)</span>
              </div>
              <div className="flex justify-between text-cyber-muted">
                <span>Cryptographic Manifest Hash:</span>
                <span className="text-purple-300">SHA-256 Digest</span>
              </div>
              <div className="flex justify-between text-cyber-muted">
                <span>Unique 76-Feature Hashes:</span>
                <span className="text-white">1,267,269 unique groups</span>
              </div>
              <div className="flex justify-between text-cyber-muted">
                <span>Train-Test Group Overlap:</span>
                <span className="text-emerald-400 font-bold">0 records (Zero Leakage)</span>
              </div>
              <div className="flex justify-between text-cyber-muted">
                <span>Task Train Hash Overlaps:</span>
                <span className="text-emerald-400 font-bold">0 records (T1 ∩ T2 ∩ T3 = ∅)</span>
              </div>
            </div>
            <p>
              By grouping identical feature vectors via <strong>pandas-generated 64-bit row hashes</strong> (using <code>hash_pandas_object(sub_df, index=False)</code> with uint64 conversion, floating-point canonicalization, 64-bit mixing, and tuple-style column combination with changing multipliers) and assigning all identical vectors strictly to one partition, cross-split leakage is eliminated. Zero hash collisions were observed across the tested 1,629,225-flow dataset (1,267,269 unique 76-feature vectors; 1,430,217 unique 77-feature vectors). Cryptographic <strong>SHA-256</strong> digests are used separately for file, checkpoint, and manifest integrity verification.
            </p>
          </div>
        </Card>

        <Card title="Duplicate Record Count Reconciliation">
          <div className="space-y-3 text-xs text-gray-300 leading-relaxed">
            <p>
              Our Phase 3 preflight audit reconciled historical differences in reported duplicate row counts:
            </p>
            <div className="space-y-2 text-[11px] font-mono">
              <div className="flex justify-between p-2 bg-cyber-bg rounded border border-cyber-border">
                <span className="text-gray-400">138,256 duplicates:</span>
                <span className="text-white">Strict within-file exact row duplicates</span>
              </div>
              <div className="flex justify-between p-2 bg-cyber-bg rounded border border-cyber-border">
                <span className="text-gray-400">180,960 duplicates:</span>
                <span className="text-white">Cross-file duplicates including metadata columns</span>
              </div>
              <div className="flex justify-between p-2 bg-cyber-bg rounded border border-cyan-500/40">
                <span className="text-cyan-300 font-semibold">198,928 duplicates:</span>
                <span className="text-cyan-300 font-bold">Feature-only duplicates (76 model features)</span>
              </div>
            </div>
            <p className="text-[11px] text-cyber-muted">
              Policy: All repeated records were preserved because dropping identical flows would artificially alter
              the real-world prior probability of DoS and PortScan attacks.
            </p>
          </div>
        </Card>
      </div>

      {/* Visual Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <Card title="Class Distribution Overview" className="lg:col-span-2">
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 10, right: 20, left: 20, bottom: 30 }}>
                <XAxis dataKey="name" stroke="#9ca3af" fontSize={11} angle={-25} textAnchor="end" />
                <YAxis stroke="#9ca3af" fontSize={11} tickFormatter={(v) => `${(v / 1000).toFixed(0)}k`} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#111827', borderColor: '#374151', borderRadius: '8px', fontSize: '12px' }}
                  formatter={(val: any) => [Number(val).toLocaleString(), 'Flows']}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }} />
                <Bar dataKey="Train" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Val" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Test" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title="Benchmark Proportion">
          <div className="h-72 w-full flex flex-col items-center justify-center">
            <ResponsiveContainer width="100%" height="80%">
              <PieChart>
                <Pie
                  data={pieData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={50}
                  outerRadius={80}
                  paddingAngle={2}
                >
                  {pieData.map((_, index) => (
                    <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{ backgroundColor: '#111827', borderColor: '#374151', borderRadius: '8px', fontSize: '12px' }}
                  formatter={(val: any) => [Number(val).toLocaleString(), 'Total Flows']}
                />
              </PieChart>
            </ResponsiveContainer>
            <div className="text-[11px] font-mono text-cyber-muted text-center">
              BENIGN flows represent 67.4% of benchmark pool
            </div>
          </div>
        </Card>
      </div>

      {/* Class Distribution Table */}
      <Card title={`Partition Breakdown by Class (${selectedSetting === 'without_destination_port' ? '76 Features' : '77 Features'})`}>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-cyber-bg/80 text-cyber-muted font-mono uppercase text-[10px] border-b border-cyber-border">
              <tr>
                <th className="py-2.5 px-3">Class</th>
                <th className="py-2.5 px-3 text-right">Total Pool</th>
                <th className="py-2.5 px-3 text-right">Global Train</th>
                <th className="py-2.5 px-3 text-right">Global Val</th>
                <th className="py-2.5 px-3 text-right">Global Test</th>
                <th className="py-2.5 px-3 text-right text-cyan-400">Task 1 Train</th>
                <th className="py-2.5 px-3 text-right text-cyan-400">Task 2 Train</th>
                <th className="py-2.5 px-3 text-right text-cyan-400">Task 3 Train</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-cyber-border/40 font-mono">
              {filteredDist.map((r, i) => (
                <tr key={i} className="hover:bg-cyber-card/40 transition-colors">
                  <td className="py-2 px-3 font-semibold text-white flex items-center gap-2">
                    <span className="w-2 h-2 rounded-full" style={{ backgroundColor: COLORS[i % COLORS.length] }} />
                    {r.Class}
                  </td>
                  <td className="py-2 px-3 text-right text-gray-300">{parseInt(r.Total_Pool).toLocaleString()}</td>
                  <td className="py-2 px-3 text-right text-blue-400">{parseInt(r.Global_Train).toLocaleString()}</td>
                  <td className="py-2 px-3 text-right text-amber-400">{parseInt(r.Global_Val).toLocaleString()}</td>
                  <td className="py-2 px-3 text-right text-emerald-400">{parseInt(r.Global_Test).toLocaleString()}</td>
                  <td className="py-2 px-3 text-right text-gray-400">{parseInt(r.Task_1_Train).toLocaleString()}</td>
                  <td className="py-2 px-3 text-right text-gray-400">{parseInt(r.Task_2_Train).toLocaleString()}</td>
                  <td className="py-2 px-3 text-right text-gray-400">{parseInt(r.Task_3_Train).toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
            <tfoot className="bg-cyber-bg/90 font-mono font-bold text-white border-t-2 border-cyber-border">
              <tr>
                <td className="py-2.5 px-3">Total Sum</td>
                <td className="py-2.5 px-3 text-right">1,629,225</td>
                <td className="py-2.5 px-3 text-right text-blue-400">
                  {selectedSetting === 'without_destination_port' ? '1,131,592' : '1,137,450'}
                </td>
                <td className="py-2.5 px-3 text-right text-amber-400">
                  {selectedSetting === 'without_destination_port' ? '249,212' : '251,656'}
                </td>
                <td className="py-2.5 px-3 text-right text-emerald-400">
                  {selectedSetting === 'without_destination_port' ? '248,421' : '240,119'}
                </td>
                <td className="py-2.5 px-3 text-right text-cyan-400">
                  {selectedSetting === 'without_destination_port' ? '463,024' : '437,483'}
                </td>
                <td className="py-2.5 px-3 text-right text-cyan-400">
                  {selectedSetting === 'without_destination_port' ? '433,419' : '448,104'}
                </td>
                <td className="py-2.5 px-3 text-right text-cyan-400">
                  {selectedSetting === 'without_destination_port' ? '235,149' : '251,863'}
                </td>
              </tr>
            </tfoot>
          </table>
        </div>
      </Card>
    </div>
  );
};

