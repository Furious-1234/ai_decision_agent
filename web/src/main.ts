import { createApp } from 'vue'
import { ElAlert, ElButton, ElEmpty, ElTag } from 'element-plus'
import 'element-plus/dist/index.css'
import 'highlight.js/styles/github-dark.css'
import App from './App.vue'
import router from './router'
import './style.css'

const app = createApp(App)
for (const component of [ElAlert, ElButton, ElEmpty, ElTag]) {
  if (component.name) app.component(component.name, component)
}
app.use(router).mount('#app')
