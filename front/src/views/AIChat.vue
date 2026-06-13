<template>
  <div class="ai-chat-container">
    <van-nav-bar
      title="AI问答"
      fixed
      right-text="会话"
      @click-right="goToSessions"
    />

    <div class="chat-content">
      <div class="messages-container" ref="messagesContainer">
        <div
          v-for="(message, index) in messages"
          :key="index"
          :class="['message', message.role === 'user' ? 'user-message' : 'ai-message']"
        >
          <div class="message-content">
            <div v-if="message.role === 'assistant' && message.content === ''" class="typing-indicator">
              <span></span>
              <span></span>
              <span></span>
            </div>
            <div v-else v-html="formatMessage(message.content)"></div>
          </div>
        </div>
      </div>

      <!-- 已选文件预览 -->
      <div v-if="selectedFile" class="file-preview">
        <div class="file-info">
          <span class="file-icon">📄</span>
          <span class="file-name">{{ selectedFile.name }}</span>
          <span class="file-size">{{ formatFileSize(selectedFile.size) }}</span>
        </div>
        <van-loading v-if="isUploading" size="16px" />
        <span v-else-if="uploadError" class="upload-error">上传失败</span>
        <span v-else-if="uploadSuccess" class="upload-success">✓ 已上传</span>
        <van-icon name="cross" class="remove-file" @click="clearFile" />
      </div>

      <div class="input-container">
        <!-- 文件选择器（隐藏） -->
        <input
          ref="fileInputRef"
          type="file"
          accept=".txt,.pdf,.md,.pptx,.docx"
          style="display: none"
          @change="handleFileSelect"
        />
        <!-- 文件上传按钮 -->
        <span class="attach-button" @click="triggerFileInput">+</span>

        <van-field
          v-model="userInput"
          rows="1"
          autosize
          type="textarea"
          placeholder="请输入问题..."
          class="chat-input"
          @keypress.enter.prevent="sendMessage"
        />
        <van-button
          type="primary"
          class="send-button"
          :disabled="isLoading || isUploading || (!userInput.trim() && !selectedFile)"
          @click="sendMessage"
        >
          发送
        </van-button>
      </div>
    </div>

    <tab-bar />
  </div>
</template>

<script setup>
import { ref, onMounted, nextTick, watch } from 'vue';
import { useRouter, useRoute } from 'vue-router';
import TabBar from '../components/TabBar.vue';
import { showToast } from 'vant';
import { marked } from 'marked';
import { markedHighlight } from 'marked-highlight';
import DOMPurify from 'dompurify';
import hljs from 'highlight.js';
import 'highlight.js/styles/monokai-sublime.css';
import 'highlight.js/lib/common';
import { apiConfig } from '../config/api';
import { useUserStore } from '../store/user';
import { useSessionStore } from '../store/session';

// 聊天消息
const messages = ref([
  { role: 'assistant', content: '你好！我是AI助手，有什么可以帮助你的吗？' }
]);
const userInput = ref('');
const messagesContainer = ref(null);
const fileInputRef = ref(null);
const isLoading = ref(false);
const isUploading = ref(false);
const sessionId = ref('');
const hasJumped = ref(false);

// 文件上传状态
const selectedFile = ref(null);
const uploadSuccess = ref(false);
const uploadError = ref(false);

const router = useRouter();
const route = useRoute();
const userStore = useUserStore();
const sessionStore = useSessionStore();

// 配置marked
marked.use(markedHighlight({
  langPrefix: 'hljs language-',
  highlight(code, lang) {
    const language = hljs.getLanguage(lang) ? lang : 'plaintext';
    return hljs.highlight(code, { language }).value;
  }
}));

const formatMessage = (content) => {
  if (!content) return '';
  try {
    const parsed = marked(content, { breaks: true, gfm: true, headerIds: false, mangle: false });
    return DOMPurify.sanitize(parsed);
  } catch (error) {
    return content;
  }
};

// ========== 文件上传 ==========
const formatFileSize = (bytes) => {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
};

const triggerFileInput = () => {
  fileInputRef.value?.click();
};

const handleFileSelect = (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const ext = '.' + file.name.split('.').pop().toLowerCase();
  if (!['.txt', '.pdf', '.md', '.pptx', '.docx'].includes(ext)) {
    showToast('仅支持 TXT、PDF、Markdown、PPTX、DOCX');
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    showToast('文件大小不能超过 20MB');
    return;
  }
  selectedFile.value = file;
  uploadSuccess.value = false;
  uploadError.value = false;
};

const clearFile = () => {
  selectedFile.value = null;
  uploadSuccess.value = false;
  uploadError.value = false;
  if (fileInputRef.value) fileInputRef.value.value = '';
};

const uploadFile = async (file) => {
  const token = localStorage.getItem('jwt_token') || userStore.token;
  const formData = new FormData();
  formData.append('file', file);
  const response = await fetch('/api/vector/add/single', {
    method: 'POST',
    headers: { 'Authorization': `Bearer ${token}` },
    body: formData
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || `上传失败 (${response.status})`);
  }
  return await response.json();
};
// ========== 文件上传结束 ==========

const sendMessage = async () => {
  if (isLoading.value || isUploading.value) return;
  if (!userInput.value.trim() && !selectedFile.value) return;

  if (!userStore.getLoginStatus) {
    showToast('请先登录');
    return;
  }

  isLoading.value = true;

  try {
    // 有文件先上传
    if (selectedFile.value && !uploadSuccess.value) {
      isUploading.value = true;
      uploadError.value = false;
      messages.value.push({ role: 'user', content: `正在上传文件: ${selectedFile.value.name}...` });
      await nextTick();
      scrollToBottom();
      try {
        await uploadFile(selectedFile.value);
        uploadSuccess.value = true;
        messages.value[messages.value.length - 1].content = `已上传文件: ${selectedFile.value.name}`;
      } catch (err) {
        uploadError.value = true;
        messages.value[messages.value.length - 1].content = `文件上传失败: ${err.message}`;
        return;
      } finally {
        isUploading.value = false;
      }
    }

    // 发文本消息
    const userMessage = userInput.value.trim();
    if (userMessage) {
      messages.value.push({ role: 'user', content: userMessage });
      userInput.value = '';
      messages.value.push({ role: 'assistant', content: '' });
      await nextTick();
      scrollToBottom();
      await fetchAIResponse(userMessage);
    }

    clearFile();
  } catch (error) {
    messages.value[messages.value.length - 1].content = `发生错误: ${error.message || '请检查网络'}`;
  } finally {
    isLoading.value = false;
    isUploading.value = false;
    await nextTick();
    scrollToBottom();
  }
};

const fetchAIResponse = async (userMessage) => {
  try {
    const url = '/api/agent/query/stream';
    const token = localStorage.getItem('jwt_token') || userStore.token;

    const response = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${token}`
      },
      body: JSON.stringify({
        session_id: sessionId.value || undefined,
        query: userMessage
      })
    });

    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || `HTTP error! status: ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let aiResponse = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          const data = line.slice(6);
          if (!data) continue;
          try {
            const json = JSON.parse(data);
            switch (json.type) {
              case 'response':
                const content = json.content || '';
                if (content) {
                  aiResponse += content;
                  const displayContent = messages.value[messages.value.length - 1].content || '';
                  const remainingContent = aiResponse.substring(displayContent.length);
                  for (const char of remainingContent) {
                    messages.value[messages.value.length - 1].content += char;
                    await nextTick();
                    scrollToBottom();
                    await new Promise(resolve => setTimeout(resolve, 8));
                  }
                }
                if (json.session_id) sessionId.value = json.session_id;
                break;
              case 'done':
                if (json.session_id) {
                  sessionId.value = json.session_id;
                  if (!route.params.sessionId) router.push(`/aichat/${json.session_id}`);
                }
                break;
              case 'error':
                throw new Error(json.content || 'API错误');
            }
          } catch (e) {
            console.error('SSE parse error:', e);
          }
        }
      }
    }

    if (!aiResponse) {
      messages.value[messages.value.length - 1].content = '抱歉，我无法生成回复。';
    }
  } catch (error) {
    console.error('Fetch error:', error);
    throw error;
  }
};

const goToSessions = () => { router.push('/sessions'); };

const scrollToBottom = () => {
  if (messagesContainer.value) {
    messagesContainer.value.scrollTop = messagesContainer.value.scrollHeight;
  }
};

watch(messages, () => { nextTick(() => scrollToBottom()); }, { deep: true });

watch(() => route.params.sessionId, async (newSessionId) => {
  if (newSessionId) {
    try {
      const result = await sessionStore.getSession(newSessionId);
      if (result.success && sessionStore.currentSession) {
        loadSessionHistory(sessionStore.currentSession);
      }
    } catch (error) {
      console.error('加载会话历史失败:', error);
    }
  }
}, { immediate: true });

onMounted(async () => {
  const routeSessionId = route.params.sessionId;
  if (routeSessionId) {
    try {
      const result = await sessionStore.getSession(routeSessionId);
      if (result.success && sessionStore.currentSession) {
        loadSessionHistory(sessionStore.currentSession);
      }
    } catch (error) {
      console.error('加载会话历史失败:', error);
    }
  } else if (sessionStore.currentSession) {
    loadSessionHistory(sessionStore.currentSession);
  }
  scrollToBottom();
});

const loadSessionHistory = (session) => {
  if (session.history && session.history.length > 0) {
    messages.value = [];
    session.history.forEach(([userMsg, aiMsg]) => {
      messages.value.push({ role: 'user', content: userMsg });
      messages.value.push({ role: 'assistant', content: aiMsg });
    });
    sessionId.value = session.session_id;
  }
};
</script>

<style scoped>
.ai-chat-container {
  display: flex;
  flex-direction: column;
  height: 100vh;
  padding-top: 46px;
  padding-bottom: 50px;
  box-sizing: border-box;
}

.chat-content {
  flex: 1;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.messages-container {
  flex: 1;
  overflow-y: auto;
  padding: 10px;
}

.message {
  margin-bottom: 10px;
  max-width: 80%;
}

.user-message { margin-left: auto; }
.ai-message { margin-right: auto; }

.message-content {
  padding: 10px;
  border-radius: 10px;
  word-break: break-word;
}

.user-message .message-content {
  background-color: #007aff;
  color: white;
}

.ai-message .message-content {
  background-color: #f2f2f2;
  color: #333;
}

/* 文件预览条 */
.file-preview {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 12px;
  margin: 0 10px;
  background-color: #f0f9ff;
  border: 1px solid #bae6fd;
  border-radius: 8px;
  font-size: 13px;
}

.file-info {
  display: flex;
  align-items: center;
  gap: 6px;
  overflow: hidden;
}

.file-icon { font-size: 18px; flex-shrink: 0; }

.file-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  max-width: 140px;
}

.file-size { color: #999; flex-shrink: 0; }
.upload-success { color: #07c160; font-weight: bold; flex-shrink: 0; }
.upload-error { color: #ee0a24; flex-shrink: 0; }
.remove-file { color: #999; cursor: pointer; flex-shrink: 0; }

.input-container {
  display: flex;
  align-items: flex-end;
  padding: 10px;
  border-top: 1px solid #eee;
  background-color: #fff;
  gap: 8px;
}

.attach-button {
  flex-shrink: 0;
  width: 36px;
  height: 36px;
  min-width: 36px;
  border-radius: 50%;
  background-color: #f5f5f5;
  border: 1px solid #ddd;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 24px;
  font-weight: bold;
  color: #666;
  cursor: pointer;
  user-select: none;
}

.chat-input { flex: 1; }
.send-button { flex-shrink: 0; align-self: flex-end; }

/* 打字指示器 */
.typing-indicator { display: flex; padding: 5px; }
.typing-indicator span {
  height: 8px; width: 8px;
  background-color: #999;
  border-radius: 50%;
  margin: 0 2px;
  display: inline-block;
  animation: bounce 1.5s infinite ease-in-out;
}
.typing-indicator span:nth-child(2) { animation-delay: 0.2s; }
.typing-indicator span:nth-child(3) { animation-delay: 0.4s; }

@keyframes bounce {
  0%, 60%, 100% { transform: translateY(0); }
  30% { transform: translateY(-5px); }
}

/* Markdown */
:deep(pre) { background-color: #1e1e1e; padding: 15px; border-radius: 6px; overflow-x: auto; margin: 10px 0; color: #d4d4d4; }
:deep(pre code) { background-color: transparent; padding: 0; color: #d4d4d4; }
:deep(code) { font-family: 'Consolas', 'Monaco', monospace; background-color: rgba(0,0,0,0.05); padding: 2px 6px; border-radius: 4px; font-size: 0.9em; }
:deep(p) { margin: 8px 0; line-height: 1.5; }
:deep(ul), :deep(ol) { padding-left: 20px; margin: 8px 0; }
:deep(li) { margin: 4px 0; line-height: 1.5; }
:deep(a) { color: #1989fa; text-decoration: none; }
:deep(h1),:deep(h2),:deep(h3),:deep(h4),:deep(h5),:deep(h6) { margin: 12px 0 8px 0; font-weight: bold; }
:deep(h1) { font-size: 1.5em; }
:deep(h2) { font-size: 1.3em; }
:deep(h3) { font-size: 1.1em; }
:deep(blockquote) { border-left: 4px solid #1989fa; padding: 8px 12px; margin: 10px 0; color: #666; background: #f9f9f9; border-radius: 0 4px 4px 0; }
:deep(hr) { border: 0; border-top: 1px solid #eee; margin: 16px 0; }
:deep(img) { max-width: 100%; border-radius: 4px; margin: 8px 0; }
:deep(table) { width: 100%; border-collapse: collapse; margin: 10px 0; }
:deep(th),:deep(td) { border: 1px solid #ddd; padding: 8px; text-align: left; }
:deep(th) { background-color: #f2f2f2; font-weight: bold; }
</style>
