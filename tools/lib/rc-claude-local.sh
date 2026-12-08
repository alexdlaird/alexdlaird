claude-local() {
  ANTHROPIC_BASE_URL="http://cortex:11434" \
  ANTHROPIC_AUTH_TOKEN="ollama" \
  ANTHROPIC_DEFAULT_OPUS_MODEL="cortex" \
  ANTHROPIC_DEFAULT_SONNET_MODEL="cortex" \
  ANTHROPIC_DEFAULT_HAIKU_MODEL="cortex" \
  CLAUDE_CODE_MAX_CONTEXT_TOKENS="262144" \
  claude --model cortex "$@"
}
