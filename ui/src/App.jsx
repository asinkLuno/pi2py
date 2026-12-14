import { useEffect, useMemo, useRef, useState } from 'react';
import { Alert, Layout, Segmented, Space, Table, Tag, Typography, theme } from 'antd';
import { ApartmentOutlined, CloseOutlined } from '@ant-design/icons';
import mermaid from 'mermaid';
import MessageList, { useAttemptMessages, useEvents } from './Messages';

const { Text, Paragraph } = Typography;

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

/** Re-fetch shortly after any event; a node start+finish pair becomes one refresh. */
function usePollOnEvents(refresh) {
  const timer = useRef(null);
  useEvents(() => {
    clearTimeout(timer.current);
    timer.current = setTimeout(refresh, 80);
  });
}

/** A diagram node (`g.node`, id like `…-state-<id>-<n>`) back to its node id, if known. */
function nodeIdOf(element, known) {
  const id = element.id || '';
  return known.find((n) => id.includes(`-state-${n}-`) || id.endsWith(`-${n}`)) ?? null;
}

function preview(value, max = 80) {
  const text = typeof value === 'string' ? value : JSON.stringify(value);
  const clean = String(text ?? '').replace(/\s+/g, ' ').trim();
  return clean.length > max ? `${clean.slice(0, max)}…` : clean;
}

function Diagram({ mermaid: text, byNode, nodes, onSelect }) {
  const [svg, setSvg] = useState('');
  const [error, setError] = useState('');
  const counter = useRef(0);
  const host = useRef(null);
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
  useEffect(() => {
    // mermaid owns the svg markup; clicks are wired up after it is in the document
    for (const g of host.current?.querySelectorAll('g.node') ?? []) {
      const nodeId = nodeIdOf(g, nodes);
      if (!nodeId) continue;
      g.style.cursor = 'pointer';
      g.addEventListener('click', () => onSelect(nodeId));
      g.setAttribute('title', nodeId);
    }
  }, [svg, nodes, onSelect]);
  if (error) return <Alert type="error" showIcon message="图渲染失败" description={error} />;
  return <div ref={host} style={{ overflow: 'auto' }} dangerouslySetInnerHTML={{ __html: svg }} />;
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
  const [selected, setSelected] = useState(null);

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
    // `#<node id>` opens that node's drawer
    const open = () => setSelected(decodeURIComponent(location.hash.slice(1)) || null);
    open();
    addEventListener('hashchange', open);
    return () => removeEventListener('hashchange', open);
  }, []);
  useEffect(() => {
    if (runId == null) return;
    getJson(`/api/runs/${runId}/attempts`).then(setAttempts).catch(() => setAttempts([]));
  }, [runId, runs]);

  const attempt = attempts.findLast((a) => a.node_id === selected) ?? null;
  const messages = useAttemptMessages(attempt?.id ?? null); // hooks stay before any early return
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
          <Diagram
            mermaid={graph.mermaid}
            byNode={byNode}
            nodes={graph.nodes ?? []}
            onSelect={setSelected}
          />
        </Layout.Content>
        <Layout.Sider width={560} theme="light" style={{ padding: 16, overflow: 'auto' }}>
          <Space direction="vertical" size="middle" style={{ width: '100%' }}>
            {attempt && (
              <>
                <Space style={{ width: '100%', justifyContent: 'space-between' }}>
                  <Space>
                    <Typography.Title level={5} style={{ margin: 0 }}>
                      {selected}
                    </Typography.Title>
                    <Tag color={STATUS[attempt.status]?.color}>{STATUS[attempt.status]?.text || attempt.status}</Tag>
                    {attempt.model && <Text type="secondary">{attempt.model}</Text>}
                  </Space>
                  <Typography.Link onClick={() => setSelected(null)}>
                    <CloseOutlined /> 关闭
                  </Typography.Link>
                </Space>
                <Paragraph type="secondary" style={{ marginBottom: 0 }}>
                  尝试 #{attempt.seq} · 输入 <Text code>{preview(attempt.inputs)}</Text>
                </Paragraph>
                {attempt.error && <Alert type="error" showIcon message={attempt.error} />}
                {messages.length ? (
                  <MessageList messages={messages} />
                ) : attempt.status === 'running' ? null : (
                  <Paragraph type="secondary">
                    函数节点没有 AI 消息。输出：<Text code>{preview(attempt.output, 160) || '—'}</Text>
                  </Paragraph>
                )}
              </>
            )}
            <Segmented block value={runId} options={runOptions} onChange={setRunId} />
            <Table
              size="small"
              rowKey="seq"
              pagination={false}
              columns={columns}
              dataSource={attempts}
              onRow={(a) => ({ onClick: () => setSelected(a.node_id), style: { cursor: 'pointer' } })}
              rowClassName={(a) => (a.node_id === selected ? 'ant-table-row-selected' : '')}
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
