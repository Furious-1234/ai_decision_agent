import { createRouter, createWebHistory } from 'vue-router'
import ChatView from './views/ChatView.vue'
import ImportView from './views/ImportView.vue'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: '/chat' },
    { path: '/chat', component: ChatView },
    { path: '/import', component: ImportView },
  ],
})

export default router
