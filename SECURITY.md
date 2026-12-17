# Security scope

Use only fictional inputs on loopback. The sandbox role is shared by every request. There is no production authentication, tenant isolation, distributed rate limiting or real tool execution. Policy checks restrict tools and arguments, and malformed recommendations fail closed. Heuristic sensitive-text checks can miss secrets. Never send real confidential data.

Keep credentials outside version control. Do not publish raw corpora, holdouts, cloud state, model checkpoints or logs here. Run data and training tools only on trusted local files. Cloud commands may incur costs. Independently verify billing and ensure any operator-supplied budget reflects actual available credits.

Report vulnerabilities privately through GitHub's private vulnerability reporting feature if available. Avoid posting keys, private inputs or sensitive logs in issues.
