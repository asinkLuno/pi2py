import { useEffect, useMemo, useRef, useState } from 'react';
import { Alert, Layout, Segmented, Space, Table, Tag, Typography, theme } from 'antd';
import { ApartmentOutlined } from '@ant-design/icons';
import mermaid from 'mermaid';

mermaid.initialize({ startOnLoad: false, securityLevel: 'loose' });

const STATUS = {
  running: { color: 'processing', text: '运行中' },
  completed: { color: 'success', text: '完成' },
  error: { color: 'error', text: '失败' },
  copied: { color: 'default', text: '沿用' },
};

const NODE_STYLE = {
  running: 'fill:#1677ff,stroke:#0958d9,color:#fff,stroke-width:3px',
  completed: 'fill:#f6ffed,stroke:#52c41a,color:#135200',
  error: 'fill:#fff2f0,stroke:#ff4d4f,color:#a8071a',
  copied: 'fill:#fafafa,stroke:#d9d9d9,color:#8c8c8c',
};

async function getJson(url) {
  const res = await fetch(url);
  const body = await res.json();
  if (!res.ok) throw new Error(body.error || res.statusText);
  return body;
}

/** node id → status of its latest attempt in the run */
function latestByNode(attempts) {
  const out = {};
  for (const a of attempts) out[a.node_id] = a.status;
  return out;
}

function usePollOnEvents(refresh) {
  useEffect(() => {
    const source = new EventSource('/api/events');
    let timer = null;
    const bump = () => {
      clearTimeout(timer);
      timer = setTimeout(refresh, 80); // a node start+finish pair is one refresh
    };
    source.onmessage = bump;
    return () => {
      clearTimeout(timer);
      source.close();
    };
  }, [refresh]);
}

function Diagram({ mermaid: text, byNode }) {
  const [svg, setSvg] = useState('');
  const [error, setError] = useState('');
  const counter = useRef(0);
  useEffect(() => {
    const styled = Object.entries(NODE_STYLE)
      .map(([status, css]) => `classDef ${status} ${css}`)
      .join('\n');
    const assigned = Object.entries(byNode).map(([node, status]) => `class ${node} ${status}`);
    const source = [text, styled, ...assigned].join('\n');
    const id = `graph-${counter.current++}`;
    mermaid
      .render(id, source)
      .then(({ svg }) => {
        setError('');
        setSvg(svg);
      })
      .catch((e) => setError(String(e)));
  }, [text, byNode]);
  if (error) return <Alert type="error" showIcon message="图渲染失败" description={error} />;
  return <div style={{ overflow: 'auto' }} dangerouslySetInnerHTML={{ __html: svg }} />;
}

const columns = [
  { title: '#', dataIndex: 'seq', width: 48 },
  { title: '节点', dataIndex: 'node_id' },
  {
    title: '状态',
    dataIndex: 'status',
    render: (s) => <Tag color={STATUS[s]?.color}>{STATUS[s]?.text || s}</Tag>,
  },
  { title: '模型', dataIndex: 'model', render: (m) => m || '—' },
  {
    title: '用量',
    dataIndex: 'usage',
    render: (u) => (u?.input_tokens != null ? `${u.input_tokens}→${u.output_tokens} tok · $${Number(u.cost).toFixed(4)}` : '—'),
  },
  {
    title: '耗时',
    dataIndex: 'started_at',
    render: (_, a) => (a.finished_at ? `${(new Date(a.finished_at) - new Date(a.started_at)).toFixed(0)} ms` : '—'),
  },
];

const runColumns = [
  { title: 'ID', dataIndex: 'id', width: 60 },
  {
    title: '状态',
    dataIndex: 'status',
    render: (s) => <Tag color={STATUS[s]?.color}>{STATUS[s]?.text || s}</Tag>,
  },
  { title: '开始', dataIndex: 'created_at', render: (t) => new Date(t).toLocaleTimeString() },
  {
    title: '重跑自',
    dataIndex: 'from_node',
    render: (n, r) => (r.parent_run_id ? `#${r.parent_run_id} · ${n}` : '—'),
  },
];

export default function App() {
  const {
    token: { colorBgContainer },
  } = theme.useToken();
  const [graph, setGraph] = useState(null);
  const [runs, setRuns] = useState([]);
  const [runId, setRunId] = useState(null);
  const [attempts, setAttempts] = useState([]);

  const refresh = useMemo(
    () => async () => {
      try {
        const [g, r] = await Promise.all([getJson('/api/graph'), getJson('/api/runs')]);
        setGraph(g);
        setRuns(r);
        setRunId((id) => id ?? r.at(-1)?.id ?? null);
      } catch (e) {
        setGraph({ error: String(e) });
      }
    },
    [],
  );
  useEffect(() => {
    refresh();
  }, [refresh]);
  usePollOnEvents(refresh);
  useEffect(() => {
    if (runId == null) return;
    getJson(`/api/runs/${runId}/attempts`).then(setAttempts).catch(() => setAttempts([]));
  }, [runId, runs]);

  if (!graph) return null;
  if (graph.error)
    return <Alert type="warning" showIcon message="无法连接 harness" description={graph.error} />;

  const byNode = latestByNode(attempts);
  const runOptions = [...runs].reverse().map((r) => ({ value: r.id, label: `run #${r.id} · ${STATUS[r.status]?.text || r.status}` }));

  return (
    <Layout style={{ height: '100vh' }}>
      <Layout.Header style={{ color: '#fff', fontSize: 16 }}>
        <Space>
          <ApartmentOutlined />
          <Typography.Text strong style={{ color: '#fff' }}>
            {graph.name}
          </Typography.Text>
        </Space>
      </Layout.Header>
      <Layout>
        <Layout.Content style={{ padding: 16, background: colorBgContainer }}>
          <Diagram mermaid={graph.mermaid} byNode={byNode} />
        </Layout.Content>
        <Layout.Sider width={560} theme="light" style={{ padding: 16, overflow: 'auto' }}>
          <Space direction="vertical" size="middle" style={{ width: '100%' }}>
            <Segmented block value={runId} options={runOptions} onChange={setRunId} />
            <Table
              size="small"
              rowKey="seq"
              pagination={false}
              columns={columns}
              dataSource={attempts}
              title={() => '节点尝试'}
            />
            <Table
              size="small"
              rowKey="id"
              pagination={false}
              columns={runColumns}
              dataSource={[...runs].reverse()}
              title={() => '运行记录'}
            />
          </Space>
        </Layout.Sider>
      </Layout>
    </Layout>
  );
}
