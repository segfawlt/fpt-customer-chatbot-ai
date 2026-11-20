# FPT Software IT & Information Security Policy

## 1. Password & Multi-Factor Authentication (MFA)

Corporate account passwords must be at least 12 characters long, include uppercase, lowercase, digits, and special characters, and rotate every 90 days. MFA is mandatory for all SSO logins.

Employees can complete a self-service password reset anytime at https://id.fpt.com using their registered MFA device. Entering 5 consecutive failed login attempts automatically locks the account for 30 minutes and displays error code AUTH-423; urgent unlocks can be requested through the IT Helpdesk.

## 2. VPN & Remote Network Access

Connecting to internal Git repositories, CI servers, or staging environments from outside the office requires the FPT GlobalProtect VPN client.

If GlobalProtect displays error VPN-403, it indicates an expired client certificate. To resolve VPN-403, regenerate your personal certificate under IT Self-Service > Certificates and restart the GlobalProtect service. Split-tunneling is strictly prohibited when connected to customer Offshore Development Center (ODC) networks.

## 3. Approved Software & Data Security

Local administrator privileges on corporate laptops are disabled by default to prevent unauthorized software execution. Employees who need approved developer tools or IDE plugins must submit an IT request referencing code IT-SW-01.

Uploading customer source code, internal policy documents, database dumps, or .env secret files to personal cloud drives (such as personal Google Drive, Dropbox, or public AI chat tools) is strictly prohibited and constitutes a Tier-1 security violation.
