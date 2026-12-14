import { useEffect, useRef, useState } from 'react';
import { Alert, Collapse, Empty, Space, Tag, Typography, theme } from 'antd';
import { ToolOutlined, UserOutlined } from '@ant-design/icons';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

const { Text, Paragraph } = Typography;

/** One SSE connection shared by every subscriber (ref-counted). */
const listeners = new Set();
let source = null;

function connect() {
  if (source) return;
  source = new EventSource('/api/events');
  source.onmessage = (m) => {
    let event;
    try {
      event = JSON.parse(m.data);
    } catch {
      return;
    }
    for (const fn of listeners) fn(event);
  };
}

/** Subscribe to harness events; the handler may change every render. */
export function useEvents(handler) {
  const ref = useRef(handler);
  ref.current = handler;
  useEffect(() => {
    const forward = (event) => ref.current(event);
    listeners.add(forward);
    connect();
    return () => {
      listeners.delete(forward);
      if (listeners.size === 0 && source) {
        source.close();
        source = null;
      }
    };
  }, []);
}

/** Apply one `attempt_messages` patch (op "set" | "delta") to a message list. */
export function applyPatch(messages, patch) {
  const index = patch.index;
  if (patch.op === 'set') {
    if (index === messages.length) return [...messages, patch.message];
    return messages.map((m, i) => (i === index ? patch.message : m));
  }
  if (patch.op === 'delta' && messages[index]) {
    return messages.map((m, i) => {
      if (i !== index) return m;
      const blocks = [...m.blocks];
      const last = blocks.at(-1);
      const field = patch.field;
      if (last?.type === field) blocks[blocks.length - 1] = { ...last, [field]: last[field] + patch.delta };
      else blocks.push({ type: field, [field]: patch.delta });
      return { ...m, blocks };
    });
  }
  return messages;
}

/** The tidy messages of one attempt, kept current while the attempt streams. */
export function useAttemptMessages(attemptId) {
  const [messages, setMessages] = useState([]);
  useEffect(() => {
    setMessages([]);
    if (attemptId == null) return undefined;
    let alive = true;
    getJson(`/api/attempts/${attemptId}/messages`)
      .then((m) => alive && setMessages(m))
      .catch(() => alive && setMessages([]));
    return () => {
      alive = false;
    };
  }, [attemptId]);
  useEvents((e) => {
    if (e.type !== 'attempt_messages' || e.attempt_id !== attemptId) return;
    setMessages((prev) => applyPatch(prev, e));
  });
  return messages;
}

async function getJson(url) {
  const res = await fetch(url);
  const body = await res.json();
  if (!res.ok) throw new Error(body.error || res.statusText);
  return body;
}

function preview(text, max = 60) {
  const clean = String(text ?? '').replace(/\s+/g, ' ').trim();
  return clean.length > max ? `${clean.slice(0, max)}…` : clean;
}

function Thinking({ text }) {
  if (!text?.trim()) return null;
  return (
    <Collapse
      size="small"
      items={[{
        key: 'thinking',
        label: (
          <Text type="secondary" italic>
            思考 · {preview(text)}
          </Text>
        ),
        children: (
          <Paragraph type="secondary" style={{ whiteSpace: 'pre-wrap', marginBottom: 0 }}>
            {text}
          </Paragraph>
        ),
      }]}
    />
  );
}

function ToolCall({ block, result }) {
  return (
    <Space direction="vertical" size={4} style={{ width: '100%' }}>
      <Space wrap>
        <ToolOutlined />
        <Text strong>{block.name}</Text>
        {!result && (
          <Tag color="processing" style={{ marginInlineEnd: 0 }}>
            运行中
          </Tag>
        )}
      </Space>
      {block.arguments != null && (
        <pre style={{ margin: 0, whiteSpace: 'pre-wrap', wordBreak: 'break-all' }}>
          {typeof block.arguments === 'string' ? block.arguments : JSON.stringify(block.arguments, null, 2)}
        </pre>
      )}
    </Space>
  );
}

function ToolResult({ message }) {
  const {
    token: { colorErrorBg },
  } = theme.useToken();
  const long = message.content.length > 400;
  const body = (
    <pre style={{ margin: 0, whiteSpace: 'pre-wrap', wordBreak: 'break-all' }}>{message.content || '(空)'}</pre>
  );
  return (
    <div
      style={{
        borderLeft: `3px solid ${message.isError ? '#ff4d4f' : '#d9d9d9'}`,
        paddingLeft: 8,
        background: message.isError ? colorErrorBg : undefined,
      }}
    >
      <Text type={message.isError ? 'danger' : 'secondary'}>
        ↳ {message.toolName}
        {message.isError && ' · 失败'}
        {message.durationMs != null && ` · ${message.durationMs} ms`}
      </Text>
      {long ? (
        <Collapse
          size="small"
          items={[{ key: 'result', label: `展开结果 (${message.content.length} 字符)`, children: body }]}
        />
      ) : (
        body
      )}
    </div>
  );
}

function Assistant({ message, results }) {
  return (
    <Space direction="vertical" size={8} style={{ width: '100%' }}>
      {message.blocks?.map((block, i) => {
        if (block.type === 'thinking') return <Thinking key={i} text={block.thinking} />;
        if (block.type === 'text' && block.text.trim())
          return <ReactMarkdown key={i} remarkPlugins={[remarkGfm]}>{block.text}</ReactMarkdown>;
        if (block.type === 'toolCall')
          return <ToolCall key={i} block={block} result={results.get(block.id)} />;
        return null;
      })}
      {!message.blocks?.length && (
        <Text type="secondary">
          <Tag color="processing">生成中</Tag>
        </Text>
      )}
    </Space>
  );
}

/** The conversation of one attempt, pi-web style: reasoning collapsed, markdown text, tool cards. */
export default function MessageList({ messages }) {
  const results = new Map(messages.filter((m) => m.role === 'toolResult').map((m) => [m.toolCallId, m]));
  const views = messages.map((m, i) => {
    if (m.role === 'assistant') return <Assistant key={i} message={m} results={results} />;
    if (m.role === 'toolResult') return <ToolResult key={i} message={m} />;
    if (m.role === 'user')
      return (
        <Paragraph key={i} style={{ whiteSpace: 'pre-wrap', marginBottom: 0 }}>
          <UserOutlined /> {m.text}
        </Paragraph>
      );
    return null;
  });
  if (!views.length) return <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="等待模型输出…" />;
  return (
    <Space direction="vertical" size={12} style={{ width: '100%' }}>
      {views}
    </Space>
  );
}

