import nextConfig from "eslint-config-next/core-web-vitals";
import nextTypeScriptConfig from "eslint-config-next/typescript";

const eslintConfig = [
  ...nextConfig,
  ...nextTypeScriptConfig,
  {
    ignores: [".next/**", "node_modules/**", ".venv/**", "data/**", "outputs/**"],
  },
];

export default eslintConfig;
