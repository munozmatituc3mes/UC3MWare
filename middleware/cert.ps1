# Crear archivo de configuración
@"
[req]
default_bits       = 2048
prompt             = no
default_md         = sha256
req_extensions     = req_ext
distinguished_name = dn

[dn]
C = US
ST = Local
L = Local
O = MyOrg
OU = Dev
CN = localhost

[req_ext]
subjectAltName = @alt_names

[alt_names]
DNS.1 = localhost
IP.1 = 127.0.0.1
"@ | Set-Content san.cnf

# Generar clave y certificado autofirmado
openssl req -x509 -nodes -days 365 -newkey rsa:2048 `
    -keyout cert.key -out cert.pem -config san.cnf

Write-Host "Certificado generado como cert.pem (clave: cert.key)"
